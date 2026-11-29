from datetime import datetime, timezone
import logging
from typing import Any

import httpx
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import get_settings
from db import get_mongodb_resources, get_specs_collection, get_vector_store
from state import YouIState

logger = logging.getLogger("youi.integrations")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_pages_markdown(pillars: dict) -> str:
    return "\n\n".join(
        "### {name}\n- {sections}".format(
            name=page.get("name", "Page"),
            sections="\n- ".join(page.get("sections", [])),
        )
        for page in pillars.get("desired_pages", [])
    )


# ---------------------------------------------------------------------------
# Node: prepare_final_output
# ---------------------------------------------------------------------------

def prepare_final_output_node(state: YouIState) -> dict[str, Any]:
    spec = state.get("spec", {})
    pillars = spec.get("pillars", {})
    judge_data = state.get("judgment", {})
    still_duplicate = bool(judge_data.get("is_duplicate", False))
    status = "needs_review" if still_duplicate else "approved"

    project_name = spec.get("project_name", "Untitled")
    doc_title = f"{spec['project_name']} UI Design Specification"

    brand = pillars.get("brand_identity", {})
    audience = pillars.get("target_audience", {})
    palette = pillars.get("color_palette", {})
    tokens = palette.get("tokens", {})
    typography = pillars.get("typography", {})
    cta = pillars.get("call_to_action", {})
    components = spec.get("components_and_microinteractions", [])

    pages_markdown = _build_pages_markdown(pillars)

    formatted_doc_text = (
        f"{doc_title}\n"
        "YouI Complete Design Specification\n\n"
        "## Brand & Visual Direction\n"
        f"- Industry: {spec.get('industry', '')}\n"
        f"- Vibe: {', '.join(brand.get('vibe_keywords', []))} ({brand.get('visual_archetype', '')})\n"
        f"- Target Audience: {audience.get('primary_persona', '')} ({audience.get('device_priority', '')})\n"
        f"- Theme & Palette Mood: {palette.get('theme_mode', '')} \u2014 {palette.get('mood', '')}\n"
        f"- Colors: BG {tokens.get('background', '')} | Surface {tokens.get('surface', '')} "
        f"| Primary {tokens.get('primary', '')} | Accent {tokens.get('accent', '')} "
        f"| Text {tokens.get('text_primary', '')}\n"
        f"- Typography: {typography.get('heading_font', '')} (Headings) + "
        f"{typography.get('body_font', '')} (Body) \u2014 {typography.get('pairing_style', '')}\n\n"
        "## Global Layout & CTA Strategy\n"
        f"- Primary CTA: \"{cta.get('primary_cta_text', '')}\" ({cta.get('cta_style', '')})\n"
        f"- Placement: {cta.get('placement_strategy', '')}\n\n"
        f"## Screen-by-Screen Wireframe Breakdown\n{pages_markdown}\n\n"
        "## Component & Micro-interaction Checklist\n"
        f"- " + "\n- ".join(components) + "\n\n"
        "---\n"
        f"Spec ID: {state.get('spec_id', '')} | "
        f"Uniqueness Status: {status} | "
        f"Regeneration Attempts: {state.get('attempt', 0)}"
    )

    return {
        "status": status,
        "doc_title": doc_title,
        "formatted_doc_text": formatted_doc_text,
        "final_output": formatted_doc_text,
    }


# ---------------------------------------------------------------------------
# Node: persist_spec
# ---------------------------------------------------------------------------

def persist_spec_node(state: YouIState) -> dict[str, Any]:
    spec = state.get("spec", {})
    spec_id = state.get("spec_id")
    if not spec_id or not spec:
        return {}

    resources = get_mongodb_resources()
    created_at = datetime.now(timezone.utc).isoformat()

    # 1. Insert full spec document into design_specs
    full_doc = {
        "spec_id": spec_id,
        "project_name": spec.get("project_name", ""),
        "industry": spec.get("industry", ""),
        "status": state.get("status", "approved"),
        "attempts_used": state.get("attempt", 0),
        "created_at": created_at,
        "doc_title": state.get("doc_title", ""),
        "fingerprint_text": state.get("fingerprint_text", ""),
        "formatted_doc_text": state.get("formatted_doc_text", ""),
        "pillars": spec.get("pillars", {}),
        "components_and_microinteractions": spec.get("components_and_microinteractions", []),
    }
    resources.specs_collection.update_one(
        {"spec_id": spec_id},
        {"$set": full_doc},
        upsert=True,
    )

    # 2. Split fingerprint text and insert into design_specs_vectors via vector store
    fingerprint_text = state.get("fingerprint_text", "")
    if fingerprint_text:
        splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=0)
        chunks = splitter.split_text(fingerprint_text)
        documents = [
            Document(
                page_content=chunk,
                metadata={
                    "spec_id": spec_id,
                    "project_name": spec.get("project_name", ""),
                    "industry": spec.get("industry", ""),
                    "status": state.get("status", "approved"),
                    "created_at": created_at,
                },
            )
            for chunk in chunks
        ]
        try:
            vector_store = get_vector_store(resources.vectors_collection)
            vector_store.add_documents(documents)
        except Exception as exc:
            logger.warning("[Integrations] Vector store insert failed: %s", exc)

    return {"status": state.get("status", "approved")}


# ---------------------------------------------------------------------------
# Node: google_docs
# ---------------------------------------------------------------------------

def google_docs_node(state: YouIState) -> dict[str, Any]:
    settings = get_settings()
    credentials_file = settings.google_oauth_credentials_file
    token_file = settings.google_oauth_token_file
    folder_id = settings.google_docs_folder_id

    doc_title = state.get("doc_title", "YouI Design Specification")
    formatted_doc_text = state.get("formatted_doc_text", "")

    if not formatted_doc_text:
        return {"google_doc_id": ""}

    try:
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from google.auth.transport.requests import Request
        from googleapiclient.discovery import build
        import os

        SCOPES = ["https://www.googleapis.com/auth/documents", "https://www.googleapis.com/auth/drive.file"]

        creds = None
        if os.path.exists(token_file):
            creds = Credentials.from_authorized_user_file(token_file, SCOPES)

        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            elif os.path.exists(credentials_file):
                flow = InstalledAppFlow.from_client_secrets_file(credentials_file, SCOPES)
                creds = flow.run_local_server(port=0)
            else:
                logger.info("[Google Docs] OAuth credentials file not found. Skipping Google Docs.")
                return {"google_doc_id": ""}

            with open(token_file, "w") as token:
                token.write(creds.to_json())

        docs_service = build("docs", "v1", credentials=creds)
        drive_service = build("drive", "v3", credentials=creds)

        # Create the document
        doc = docs_service.documents().create(body={"title": doc_title}).execute()
        doc_id = doc.get("documentId")

        # Insert formatted content
        docs_service.documents().batchUpdate(
            documentId=doc_id,
            body={
                "requests": [
                    {
                        "insertText": {
                            "location": {"index": 1},
                            "text": formatted_doc_text,
                        }
                    }
                ]
            },
        ).execute()

        # Move to target folder (if not "default")
        if folder_id and folder_id != "default":
            drive_service.files().update(
                fileId=doc_id,
                addParents=folder_id,
                removeParents="root",
                fields="id, parents",
            ).execute()

        google_doc_url = f"https://docs.google.com/document/d/{doc_id}/edit"
        logger.debug("[Google Docs] Created: %s", google_doc_url)
        return {"google_doc_id": doc_id}

    except Exception as exc:
        logger.warning("[Google Docs] Integration failed: %s", exc)
        return {"google_doc_id": ""}


# ---------------------------------------------------------------------------
# Node: erpnext_sync
# ---------------------------------------------------------------------------

def erpnext_sync_node(state: YouIState) -> dict[str, Any]:
    settings = get_settings()
    base_url = settings.erpnext_base_url
    api_key = settings.erpnext_api_key
    api_secret = settings.erpnext_api_secret

    if not api_key or not api_secret:
        logger.info("[ERPNext] API credentials not set. Skipping ERPNext sync.")
        return {"erpnext_project_name": ""}

    spec_id = state.get("spec_id", "")
    spec = state.get("spec", {})
    project_name = spec.get("project_name", "Untitled")
    status = state.get("status", "approved")
    google_doc_id = state.get("google_doc_id", "")
    google_doc_url = (
        f"https://docs.google.com/document/d/{google_doc_id}/edit"
        if google_doc_id
        else ""
    )

    headers = {
        "Authorization": f"token {api_key}:{api_secret}",
        "Content-Type": "application/json",
    }

    erpnext_project_name = ""

    try:
        with httpx.Client(timeout=15) as client:
            # a. Create Project → capture data.name
            short_id = spec_id.split("_")[-1] if spec_id else ""
            erp_project_title = f"YouI — {project_name} ({short_id})" if short_id else f"YouI — {project_name}"
            project_payload = {
                "project_name": erp_project_title,
                "status": "Open",
                "description": f"YouI Spec ID: {spec_id} | Status: {status}",
            }
            resp_project = client.post(
                f"{base_url}/api/resource/Project",
                headers=headers,
                json=project_payload,
            )
            resp_project.raise_for_status()
            erpnext_project_name = resp_project.json().get("data", {}).get("name", "")
            logger.debug("[ERPNext] Project created: %s", erpnext_project_name)

            # b. Attach Comment with Google Doc link, spec_id and status
            if erpnext_project_name:
                comment_payload = {
                    "comment_type": "Info",
                    "reference_doctype": "Project",
                    "reference_name": erpnext_project_name,
                    "content": (
                        f"<b>YouI Spec ID:</b> {spec_id}<br>"
                        f"<b>Status:</b> {status}<br>"
                        f"<b>Google Doc:</b> <a href='{google_doc_url}'>{google_doc_url}</a>"
                    ),
                }
                resp_comment = client.post(
                    f"{base_url}/api/resource/Comment",
                    headers=headers,
                    json=comment_payload,
                )
                resp_comment.raise_for_status()
                logger.debug("[ERPNext] Comment attached to project %s", erpnext_project_name)

            # c. Attach File with Google Doc URL to the Project
            if erpnext_project_name and google_doc_url:
                file_payload = {
                    "file_url": google_doc_url,
                    "file_name": f"{project_name}_spec.gdoc",
                    "attached_to_doctype": "Project",
                    "attached_to_name": erpnext_project_name,
                    "is_private": 0,
                }
                resp_file = client.post(
                    f"{base_url}/api/resource/File",
                    headers=headers,
                    json=file_payload,
                )
                resp_file.raise_for_status()
                logger.debug("[ERPNext] File attached to project %s", erpnext_project_name)

    except Exception as exc:
        logger.warning("[ERPNext] Sync failed: %s", exc)

    return {"erpnext_project_name": erpnext_project_name}

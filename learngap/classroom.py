"""Google Classroom connector (read-only).

Pulls, for each Classroom course you choose: posted materials, assignment attachments, and your own marks.
Each Classroom course maps to exactly one LearnGap course (stored as course["classroom"]["course_id"]),
so syncing one course can never write into another.

Setup (once): create an OAuth "Desktop app" client in Google Cloud Console, enable the Classroom and Drive APIs,
and save the downloaded file as credentials.json in the project folder. See SETUP_GOOGLE.md.
"""
from __future__ import annotations

import datetime as dt
import io
import os
import re
from pathlib import Path

from . import config

SCOPES = [
    "https://www.googleapis.com/auth/classroom.courses.readonly",
    "https://www.googleapis.com/auth/classroom.courseworkmaterials.readonly",
    "https://www.googleapis.com/auth/classroom.coursework.me.readonly",
    "https://www.googleapis.com/auth/classroom.student-submissions.me.readonly",
    "https://www.googleapis.com/auth/classroom.announcements.readonly",
    "https://www.googleapis.com/auth/drive.readonly",
]
CLIENT_FILE = config.ROOT / "credentials.json"

GOOGLE_EXPORT = {  # Google-native file type -> (export mime type, extension)
    "application/vnd.google-apps.presentation": ("application/pdf", ".pdf"),
    "application/vnd.google-apps.document": ("application/pdf", ".pdf"),
}
SKIP_NATIVE = {"application/vnd.google-apps.spreadsheet", "application/vnd.google-apps.form",
               "application/vnd.google-apps.folder"}
from . import ingest  # noqa: E402
OK_EXT = set(ingest.ALL_EXT)
MIME_EXT = {
    "application/pdf": ".pdf", "text/plain": ".txt", "text/html": ".html", "application/x-ipynb+json": ".ipynb", "image/png": ".png", "image/jpeg": ".jpg",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "text/csv": ".csv", "text/tab-separated-values": ".tsv", "application/json": ".json", "text/markdown": ".md",
    "application/rtf": ".rtf", "text/rtf": ".rtf", "application/epub+zip": ".epub",
    "text/x-python": ".py", "application/x-python-code": ".py", "text/x-sql": ".sql", "application/sql": ".sql",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    "application/vnd.oasis.opendocument.text": ".odt", "application/vnd.oasis.opendocument.presentation": ".odp",
    "image/webp": ".webp",
}


def token_path() -> Path:
    return config.data_dir() / "google_token.json"


def is_configured() -> bool:
    return CLIENT_FILE.exists()


def is_connected() -> bool:
    return token_path().exists()


def connect(timeout: int = 240):
    """Open the Google sign-in page in the browser and store the token locally. Returns credentials."""
    from google_auth_oauthlib.flow import InstalledAppFlow

    # Google may grant a slightly different but equivalent set of scopes (for example a newer student scope name).
    # Without this, oauthlib rejects the sign-in with "Scope has changed".
    os.environ["OAUTHLIB_RELAX_TOKEN_SCOPE"] = "1"
    if not CLIENT_FILE.exists():
        raise FileNotFoundError("credentials.json not found. Follow SETUP_GOOGLE.md first.")
    flow = InstalledAppFlow.from_client_secrets_file(str(CLIENT_FILE), SCOPES)
    creds = flow.run_local_server(port=0, timeout_seconds=timeout, prompt="consent")
    token_path().write_text(creds.to_json(), encoding="utf-8")
    return creds


def disconnect():
    token_path().unlink(missing_ok=True)


def _credentials():
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    creds = Credentials.from_authorized_user_file(str(token_path()))
    if not creds.valid and creds.refresh_token:
        creds.refresh(Request())
        token_path().write_text(creds.to_json(), encoding="utf-8")
    return creds


def services():
    """(classroom, drive) API clients using the stored token."""
    from googleapiclient.discovery import build

    c = _credentials()
    return (build("classroom", "v1", credentials=c, cache_discovery=False),
            build("drive", "v3", credentials=c, cache_discovery=False))


# ------------------------------------------------------------------ listing helpers
def _pages(request_fn, key, **kw):
    token, out = None, []
    while True:
        resp = request_fn(pageToken=token, **kw).execute()
        out += resp.get(key, [])
        token = resp.get("nextPageToken")
        if not token:
            return out


def list_courses(classroom) -> list[dict]:
    rows = _pages(classroom.courses().list, "courses", courseStates=["ACTIVE"], studentId="me", pageSize=100)
    return [{"id": c["id"], "name": c.get("name", "Untitled"), "section": c.get("section", ""),
             "room": c.get("room", "")} for c in rows]


def _ts(s):
    if not s:
        return None
    try:
        return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _attachments(post):
    """Yield ('drive', id, title) or ('other', title, why) for every attachment on a post."""
    for m in post.get("materials", []) or []:
        if "driveFile" in m:
            f = m["driveFile"].get("driveFile", {})
            yield ("drive", f.get("id"), f.get("title", "file"))
        elif "link" in m:
            yield ("other", m["link"].get("title") or m["link"].get("url", "link"), "web link")
        elif "youTubeVideo" in m:
            yield ("other", m["youTubeVideo"].get("title", "video"), "video")
        elif "form" in m:
            yield ("other", m["form"].get("title", "form"), "Google Form")


def _safe_name(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .") or "file"


def download_drive_file(drive, file_id: str, title: str, dest: Path):
    """Download one Drive file into dest. Returns (path, None) or (None, reason)."""
    from googleapiclient.errors import HttpError
    from googleapiclient.http import MediaIoBaseDownload

    try:
        meta = drive.files().get(fileId=file_id, fields="id,name,mimeType,size", supportsAllDrives=True).execute()
        mime = meta.get("mimeType", "")
        if mime in SKIP_NATIVE:
            return None, "not a document (form, sheet or folder)"
        if mime in GOOGLE_EXPORT:
            exp_mime, ext = GOOGLE_EXPORT[mime]
            req = drive.files().export_media(fileId=file_id, mimeType=exp_mime)
        else:
            ext = Path(meta.get("name", title)).suffix.lower() or MIME_EXT.get(mime, "")
            if ext not in OK_EXT:
                return None, f"unsupported file type ({ext or mime})"
            req = drive.files().get_media(fileId=file_id, supportsAllDrives=True)
        stem = Path(_safe_name(meta.get("name", title))).stem
        out = dest / f"{stem}{ext}"
        n = 2
        while out.exists():
            out = dest / f"{stem} ({n}){ext}"
            n += 1
        buf = io.BytesIO()
        dl = MediaIoBaseDownload(buf, req)
        done = False
        while not done:
            _, done = dl.next_chunk()
        dest.mkdir(parents=True, exist_ok=True)
        out.write_bytes(buf.getvalue())
        return out, None
    except HttpError as e:
        code = getattr(getattr(e, "resp", None), "status", "")
        return None, "no permission to download (owner disabled it?)" if code == 403 else f"Drive error {code}"
    except Exception as e:  # network or file errors must not stop the whole sync
        return None, f"{type(e).__name__}: {e}"


# ------------------------------------------------------------------ sync
def sync_course(classroom, drive, course_id: str, dest: Path, seen: dict | None = None) -> dict:
    """Fetch everything for ONE Classroom course.

    seen: {drive_file_id: updateTime} from the previous sync, so only new or changed files are downloaded.
    Returns {materials: [Path], assignments: [Path], grades: [dict], skipped: [dict], seen: dict}.
    """
    seen = dict(seen or {})
    res = {"materials": [], "assignments": [], "grades": [], "skipped": [], "seen": seen}

    def grab(post, sub, bucket):
        stamp = post.get("updateTime", "")
        for kind, a, b in _attachments(post):
            if kind == "other":
                res["skipped"].append({"title": a, "reason": b, "post": post.get("title", "")})
                continue
            if seen.get(a) == stamp and stamp:
                continue
            path, why = download_drive_file(drive, a, b, dest / sub)
            if path:
                seen[a] = stamp
                res[bucket].append(path)
            else:
                res["skipped"].append({"title": b, "reason": why, "post": post.get("title", "")})

    for post in _pages(classroom.courses().courseWorkMaterials().list, "courseWorkMaterial", courseId=course_id):
        grab(post, "materials", "materials")
    try:
        for post in _pages(classroom.courses().announcements().list, "announcements", courseId=course_id):
            grab({**post, "title": "announcement"}, "materials", "materials")
    except Exception:
        pass  # announcements are optional

    work = _pages(classroom.courses().courseWork().list, "courseWork", courseId=course_id)
    by_id = {w["id"]: w for w in work}
    for w in work:
        grab(w, "assignments", "assignments")
    subs = _pages(classroom.courses().courseWork().studentSubmissions().list, "studentSubmissions",
                  courseId=course_id, courseWorkId="-", userId="me")
    for s in subs:
        w = by_id.get(s.get("courseWorkId"))
        grade = s.get("assignedGrade")
        if not w or grade is None or not w.get("maxPoints"):
            continue
        res["grades"].append({
            "id": f"gc:{w['id']}", "title": w.get("title", "Untitled"), "earned": float(grade), "max": float(w["maxPoints"]),
            "text": " ".join(x for x in (w.get("title"), w.get("description")) if x),
            "ts": _ts(s.get("updateTime")) or _ts(w.get("updateTime")), "type": w.get("workType", "ASSIGNMENT"),
        })
    return res

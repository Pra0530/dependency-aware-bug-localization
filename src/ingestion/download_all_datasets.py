"""Download and curate external Java bug localization datasets into data/external/."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

import httpx

EXTERNAL_DIR = Path("data/external")
SAMPLE_JAVA_REPO = Path("sample_java_repo")

HF_SEARCH_URL = "https://huggingface.co/api/datasets?search=manystubs4j"
MANYSTUBS_CANDIDATE_URLS = [
    "https://huggingface.co/api/datasets/ma-ha/ManySStuBs4J",
    "https://raw.githubusercontent.com/mast-group/ManySStuBs4J/master/dataset/sstubs.json",
    "https://raw.githubusercontent.com/mast-group/ManySStuBs4J/master/dataset/sstubsLarge.json",
]

DEFECTS4J_PROJECTS = {
    "Lang": "https://raw.githubusercontent.com/rjust/defects4j/master/framework/projects/Lang/active-bugs.csv",
    "Math": "https://raw.githubusercontent.com/rjust/defects4j/master/framework/projects/Math/active-bugs.csv",
}

BUGSWARM_ARTIFACT_URLS = [
    "https://raw.githubusercontent.com/BugSwarm/bugswarm/master/bugswarm/common/data/artifacts.json",
    "https://api.bugswarm.org/v1/artifacts?page_size=50",
]
BUGSWARM_GITHUB_REPO_URL = "https://api.github.com/repos/BugSwarm/bugswarm"


def _fetch_url(client: httpx.Client, url: str) -> dict[str, Any]:
    """Fetch a URL and return structured status, text, and error info."""
    try:
        resp = client.get(url, follow_redirects=True)
        return {
            "url": url,
            "status_code": resp.status_code,
            "ok": resp.status_code == 200,
            "text": resp.text if resp.status_code == 200 else "",
            "error": "" if resp.status_code == 200 else f"HTTP {resp.status_code}",
        }
    except Exception as exc:
        return {
            "url": url,
            "status_code": None,
            "ok": False,
            "text": "",
            "error": str(exc),
        }


def fetch_manystubs4j(
    client: httpx.Client,
    output_dir: Path = EXTERNAL_DIR,
    max_records: int = 500,
) -> dict[str, Any]:
    """Check HuggingFace and GitHub for ManySStuBs4J and save up to max_records clean entries."""
    checked: list[dict[str, Any]] = []

    # Step 1: Check HuggingFace dataset search API first
    search_res = _fetch_url(client, HF_SEARCH_URL)
    hf_search_hits: list[Any] = []
    if search_res["ok"]:
        try:
            parsed = json.loads(search_res["text"])
            if isinstance(parsed, list):
                hf_search_hits = parsed
        except json.JSONDecodeError:
            pass
    checked.append(
        {
            "url": HF_SEARCH_URL,
            "status_code": search_res["status_code"],
            "hits": len(hf_search_hits),
            "error": search_res["error"],
        }
    )

    records: list[dict[str, Any]] = []
    source_used = ""

    # Step 2: Probe candidate dataset URLs
    for url in MANYSTUBS_CANDIDATE_URLS:
        res = _fetch_url(client, url)
        checked.append(
            {
                "url": url,
                "status_code": res["status_code"],
                "error": res["error"],
            }
        )
        if not res["ok"]:
            continue
        try:
            payload = json.loads(res["text"])
        except json.JSONDecodeError:
            continue

        if isinstance(payload, list) and payload:
            for item in payload[:max_records]:
                if not isinstance(item, dict):
                    continue
                records.append(
                    {
                        "bug_type": item.get("bugType", ""),
                        "fix_commit_sha1": item.get("fixCommitSHA1", ""),
                        "fix_commit_parent_sha1": item.get("fixCommitParentSHA1", ""),
                        "bug_file_path": item.get("bugFilePath", ""),
                        "project_name": item.get("projectName", ""),
                        "source_before_fix": item.get("sourceBeforeFix", ""),
                        "source_after_fix": item.get("sourceAfterFix", ""),
                    }
                )
            source_used = url
            break

    status = "available" if records else "unavailable"
    out_payload = {
        "dataset": "ManySStuBs4J",
        "status": status,
        "source_url": source_used or None,
        "record_count": len(records),
        "checked_urls": checked,
        "records": records,
    }
    out_path = output_dir / "manystubs4j_clean.json"
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    return {
        "dataset": "ManySStuBs4J",
        "status": status,
        "record_count": len(records),
        "output_file": out_path.as_posix(),
        "checked_urls": checked,
    }


def fetch_defects4j(
    client: httpx.Client,
    output_dir: Path = EXTERNAL_DIR,
) -> dict[str, Any]:
    """Fetch Defects4J active-bugs.csv metadata for Lang and Math projects."""
    bugs: list[dict[str, Any]] = []
    project_counts: dict[str, int] = {}
    checked: list[dict[str, Any]] = []

    for project, url in DEFECTS4J_PROJECTS.items():
        res = _fetch_url(client, url)
        checked.append(
            {
                "project": project,
                "url": url,
                "status_code": res["status_code"],
                "error": res["error"],
            }
        )
        if not res["ok"]:
            project_counts[project] = 0
            continue

        reader = csv.DictReader(io.StringIO(res["text"]))
        count = 0
        for row in reader:
            bug_id = (row.get("bug.id") or "").strip()
            if not bug_id:
                continue
            bugs.append(
                {
                    "project": project,
                    "bug_id": int(bug_id) if bug_id.isdigit() else bug_id,
                    "revision_id_buggy": (row.get("revision.id.buggy") or "").strip(),
                    "revision_id_fixed": (row.get("revision.id.fixed") or "").strip(),
                    "report_id": (row.get("report.id") or "").strip(),
                    "report_url": (row.get("report.url") or "").strip(),
                }
            )
            count += 1
        project_counts[project] = count

    status = "available" if bugs else "unavailable"
    out_payload = {
        "dataset": "Defects4J",
        "status": status,
        "record_count": len(bugs),
        "project_counts": project_counts,
        "checked_urls": checked,
        "bugs": bugs,
    }
    out_path = output_dir / "defects4j_bugs.json"
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    return {
        "dataset": "Defects4J",
        "status": status,
        "record_count": len(bugs),
        "project_counts": project_counts,
        "output_file": out_path.as_posix(),
        "checked_urls": checked,
    }


def fetch_bugswarm(
    client: httpx.Client,
    output_dir: Path = EXTERNAL_DIR,
) -> dict[str, Any]:
    """Fetch BugSwarm artifacts JSON or fall back to available GitHub repository metadata."""
    checked: list[dict[str, Any]] = []
    artifacts: list[dict[str, Any]] = []
    source_used = ""

    for url in BUGSWARM_ARTIFACT_URLS:
        res = _fetch_url(client, url)
        checked.append(
            {
                "url": url,
                "status_code": res["status_code"],
                "error": res["error"],
            }
        )
        if not res["ok"]:
            continue
        try:
            payload = json.loads(res["text"])
        except json.JSONDecodeError:
            continue

        items = payload.get("_items", []) if isinstance(payload, dict) else payload
        if isinstance(items, list) and items:
            artifacts = items[:50]
            source_used = url
            break

    repo_metadata: dict[str, Any] = {}
    if not artifacts:
        gh_res = _fetch_url(client, BUGSWARM_GITHUB_REPO_URL)
        checked.append(
            {
                "url": BUGSWARM_GITHUB_REPO_URL,
                "status_code": gh_res["status_code"],
                "error": gh_res["error"],
            }
        )
        if gh_res["ok"]:
            try:
                raw_meta = json.loads(gh_res["text"])
                repo_metadata = {
                    "full_name": raw_meta.get("full_name"),
                    "description": raw_meta.get("description"),
                    "html_url": raw_meta.get("html_url"),
                    "default_branch": raw_meta.get("default_branch"),
                    "stargazers_count": raw_meta.get("stargazers_count"),
                    "forks_count": raw_meta.get("forks_count"),
                    "language": raw_meta.get("language"),
                    "updated_at": raw_meta.get("updated_at"),
                }
                source_used = BUGSWARM_GITHUB_REPO_URL
            except json.JSONDecodeError:
                pass

    status = "available" if artifacts else ("metadata_only" if repo_metadata else "unavailable")
    out_payload = {
        "dataset": "BugSwarm",
        "status": status,
        "source_url": source_used or None,
        "artifact_count": len(artifacts),
        "checked_urls": checked,
        "artifacts": artifacts,
        "repository_metadata": repo_metadata,
    }
    out_path = output_dir / "bugswarm_artifacts.json"
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    return {
        "dataset": "BugSwarm",
        "status": status,
        "artifact_count": len(artifacts),
        "has_repository_metadata": bool(repo_metadata),
        "output_file": out_path.as_posix(),
        "checked_urls": checked,
    }


def download_all_datasets(output_dir: Path = EXTERNAL_DIR) -> dict[str, Any]:
    """Download/curate ManySStuBs4J, Defects4J, and BugSwarm metadata into data/external/."""
    output_dir.mkdir(parents=True, exist_ok=True)

    with httpx.Client(timeout=20.0) as client:
        manystubs_summary = fetch_manystubs4j(client, output_dir=output_dir)
        defects4j_summary = fetch_defects4j(client, output_dir=output_dir)
        bugswarm_summary = fetch_bugswarm(client, output_dir=output_dir)

    java_files = (
        sorted(p.name for p in SAMPLE_JAVA_REPO.glob("*.java"))
        if SAMPLE_JAVA_REPO.exists()
        else []
    )

    summary = {
        "datasets": {
            "manystubs4j": manystubs_summary,
            "defects4j": defects4j_summary,
            "bugswarm": bugswarm_summary,
        },
        "sample_java_repo": {
            "path": SAMPLE_JAVA_REPO.as_posix(),
            "files": java_files,
        },
    }
    summary_path = output_dir / "all_datasets_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = download_all_datasets()
    print(json.dumps(result, indent=2))

#!/usr/bin/env bash
set -euo pipefail

HOOK_PATH=".git/hooks/post-commit"
cat <<'EOF' > "$HOOK_PATH"
#!/usr/bin/env bash
# Auto-push committed changes to origin
branch=$(git rev-parse --abbrev-ref HEAD)
echo "[auto-push] Pushing $branch to origin..."
git push origin "$branch" || echo "[auto-push] Warning: push failed (check network/auth)."
EOF

chmod +x "$HOOK_PATH"
echo "Installed auto-push hook at $HOOK_PATH"

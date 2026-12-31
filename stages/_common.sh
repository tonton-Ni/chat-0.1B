#!/usr/bin/env bash
# Shared helper library for standardized TPU training stages.
# Every stage script only needs ~15 lines by sourcing this file.

stage_init() {
  cd "${REPO_DIR:-$HOME/chat-0.1B}"
  [ -f "$HOME/.hf_env" ] && source "$HOME/.hf_env"
  set -a
  [ -f "stage.env" ] && source "stage.env"
  set +a
  export HF_MODEL_REPO="${HF_MODEL_REPO:-stanton-Ni/chat-0.1B-base}"
  export HF_DATA_REPO="${HF_DATA_REPO:-stanton-Ni/chat-0.1B-commonsense-bins}"
  mkdir -p data checkpoints/pretrain_tpu
}

ensure_hf_file() {
  local repo="$1" remote_path="$2" local_path="$3" repo_type="${4:-model}" min_bytes="${5:-1024}"
  if [ -s "$local_path" ] && [ "$(stat -c%s "$local_path" 2>/dev/null || echo 0)" -ge "$min_bytes" ]; then
    return 0
  fi
  mkdir -p "$(dirname "$local_path")"
  local url
  if [ "$repo_type" = "dataset" ]; then
    url="https://huggingface.co/datasets/${repo}/resolve/main/${remote_path}"
  else
    url="https://huggingface.co/${repo}/resolve/main/${remote_path}"
  fi
  local auth=()
  [ -n "${HF_TOKEN:-}" ] && auth=(-H "Authorization: Bearer ${HF_TOKEN}")
  echo "[common] fetching ${repo_type}:${repo}/${remote_path} -> ${local_path}"
  curl -fsSL "${auth[@]}" "$url" -o "${local_path}.tmp" && mv "${local_path}.tmp" "$local_path" || rm -f "${local_path}.tmp"
}

ensure_commonsense_bins() {
  # 1. Fast parallel pull from private HF dataset cache (~2 min for 11 GB on fresh cross-zone VM)
  ensure_hf_file "$HF_DATA_REPO" zhihu.bin   data/zhihu.bin   dataset 100000000 &
  ensure_hf_file "$HF_DATA_REPO" stories.bin data/stories.bin dataset 10000000  &
  ensure_hf_file "$HF_DATA_REPO" skypile.bin data/skypile.bin dataset 100000000 &
  ensure_hf_file "$HF_DATA_REPO" edu_p2.bin  data/edu_p2.bin  dataset 100000000 &
  wait || true

  # 2. Fallback to streaming packer only for any shard still missing
  local pids=()
  [ -s data/zhihu.bin ]   || { python3 -u prepare_commonsense_tpu.py --source zhihu   --target-tokens 800000000  > pack_zhihu.log   2>&1 & pids+=($!); }
  [ -s data/stories.bin ] || { python3 -u prepare_commonsense_tpu.py --source stories --target-tokens 500000000  > pack_stories.log 2>&1 & pids+=($!); }
  [ -s data/skypile.bin ] || { python3 -u prepare_commonsense_tpu.py --source skypile --target-tokens 3000000000 > pack_skypile.log 2>&1 & pids+=($!); }
  [ -s data/edu_p2.bin ]  || { python3 -u prepare_commonsense_tpu.py --source edu_p2  --target-tokens 2000000000 --skip-docs 3000000 > pack_edu_p2.log 2>&1 & pids+=($!); }
  for p in "${pids[@]:-}"; do
    [ -n "$p" ] && wait "$p" || true
  done
}

build_mix_string() {
  local w_zhihu="$1" w_stories="$2" w_skypile="$3" w_edu="$4"
  local mix=""
  [ -s data/zhihu.bin ]   && mix="${mix}data/zhihu.bin:${w_zhihu},"
  [ -s data/stories.bin ] && mix="${mix}data/stories.bin:${w_stories},"
  [ -s data/skypile.bin ] && mix="${mix}data/skypile.bin:${w_skypile},"
  [ -s data/edu_p2.bin ]  && mix="${mix}data/edu_p2.bin:${w_edu},"
  echo "${mix%,}"
}

upload_hf_file() {
  local local_path="$1" remote_path="$2" repo="${3:-$HF_MODEL_REPO}" repo_type="${4:-model}"
  if [ -z "${HF_TOKEN:-}" ] || [ ! -s "$local_path" ]; then
    return 0
  fi
  python3 - "$local_path" "$remote_path" "$repo" "$repo_type" <<'PY'
import os, sys
from huggingface_hub import HfApi
local_p, remote_p, repo_id, rtype = sys.argv[1:5]
HfApi(token=os.environ["HF_TOKEN"]).upload_file(
    path_or_fileobj=local_p, path_in_repo=remote_p, repo_id=repo_id, repo_type=rtype
)
print(f"[common] uploaded {local_p} -> {rtype}:{repo_id}/{remote_p}", flush=True)
PY
}

chain_next_stage() {
  if [ -n "${AUTO_NEXT_STAGE:-}" ] && [ -f "stages/${AUTO_NEXT_STAGE}.sh" ]; then
    echo "[common] chaining AUTO_NEXT_STAGE=${AUTO_NEXT_STAGE} ..."
    bash "stages/${AUTO_NEXT_STAGE}.sh"
  fi
}

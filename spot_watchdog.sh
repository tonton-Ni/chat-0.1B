#!/usr/bin/env bash
# 双区错峰 Spot TPU 自动守夜脚本（部署在 Always Free e2-micro 上，$0/月）
# 功能：
#   1. 优先检查主区 europe-west4-b 与备区 us-west1-c，任意一边在线(READY/CREATING/REPAIRING)则直接休眠，绝不双开
#   2. 两边都不在线时，先试主区再试错峰备区；均缺货则退避 120s
# 用法: nohup bash ~/spot_watchdog.sh > ~/spot_watchdog.log 2>&1 < /dev/null &

set -u

PROJECT="${PROJECT:-tonton-518511}"
PRIMARY_NAME="${PRIMARY_NAME:-dundun-spot-v5e1-europewest4b}"
PRIMARY_ZONE="${PRIMARY_ZONE:-europe-west4-b}"
BACKUP_NAME="${BACKUP_NAME:-dundun-spot-v5e1-uswest1c}"
BACKUP_ZONE="${BACKUP_ZONE:-us-west1-c}"
ACCEL_TYPE="${ACCEL_TYPE:-v5litepod-1}"
RUNTIME_VER="${RUNTIME_VER:-v2-alpha-tpuv5-lite}"
CHECK_INTERVAL="${CHECK_INTERVAL:-60}"
LOG_FILE="${LOG_FILE:-$HOME/spot_watchdog.log}"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_FILE"
}

get_state() {
  local name="$1" zone="$2"
  gcloud compute tpus tpu-vm describe "$name" \
    --project="$PROJECT" --zone="$zone" \
    --format="value(state)" 2>/dev/null || echo "MISSING"
}

try_start_or_create() {
  local name="$1" zone="$2" state="$3"
  if [ "$state" = "STOPPED" ] || [ "$state" = "PREEMPTED" ]; then
    log "尝试 start $name @ $zone (state=$state) ..."
    gcloud compute tpus tpu-vm start "$name" --project="$PROJECT" --zone="$zone" --quiet >> "$LOG_FILE" 2>&1
    return $?
  fi
  log "尝试 create Spot $name ($ACCEL_TYPE) @ $zone ..."
  gcloud compute tpus tpu-vm create "$name" \
    --project="$PROJECT" --zone="$zone" \
    --accelerator-type="$ACCEL_TYPE" \
    --version="$RUNTIME_VER" \
    --spot --quiet >> "$LOG_FILE" 2>&1
  return $?
}

is_alive() {
  local s="$1"
  [ "$s" = "READY" ] || [ "$s" = "CREATING" ] || [ "$s" = "REPAIRING" ] || [ "$s" = "STARTING" ]
}

check_once() {
  local p_state b_state
  p_state=$(get_state "$PRIMARY_NAME" "$PRIMARY_ZONE")
  b_state=$(get_state "$BACKUP_NAME" "$BACKUP_ZONE")

  if is_alive "$p_state"; then
    log "[OK] 主区在线: $PRIMARY_NAME @ $PRIMARY_ZONE ($p_state)，不双开"
    return 0
  fi
  if is_alive "$b_state"; then
    log "[OK] 备区在线: $BACKUP_NAME @ $BACKUP_ZONE ($b_state)，不双开"
    return 0
  fi

  local hour
  hour=$(date -u +%H)
  if [ "$hour" -lt 12 ]; then
    # UTC 00-11 (北京时间 08-19): 北美西区深夜更空，优先 us-west1-c
    log "[WARN] 双区均不在线，按错峰策略(UTC ${hour}h)先试北美 $BACKUP_ZONE ..."
    if try_start_or_create "$BACKUP_NAME" "$BACKUP_ZONE" "$b_state"; then
      log "[RECOVERED] 北美区已拉起: $BACKUP_NAME @ $BACKUP_ZONE"
      return 0
    fi
    log "[WARN] 北美失败，切换欧洲 $PRIMARY_ZONE ..."
    if try_start_or_create "$PRIMARY_NAME" "$PRIMARY_ZONE" "$p_state"; then
      log "[RECOVERED] 欧洲区已拉起: $PRIMARY_NAME @ $PRIMARY_ZONE"
      return 0
    fi
  else
    # UTC 12-23 (北京时间 20-07): 欧洲更空，优先 europe-west4-b
    log "[WARN] 双区均不在线，按错峰策略(UTC ${hour}h)先试欧洲 $PRIMARY_ZONE ..."
    if try_start_or_create "$PRIMARY_NAME" "$PRIMARY_ZONE" "$p_state"; then
      log "[RECOVERED] 欧洲区已拉起: $PRIMARY_NAME @ $PRIMARY_ZONE"
      return 0
    fi
    log "[WARN] 欧洲失败，切换北美 $BACKUP_ZONE ..."
    if try_start_or_create "$BACKUP_NAME" "$BACKUP_ZONE" "$b_state"; then
      log "[RECOVERED] 北美区已拉起: $BACKUP_NAME @ $BACKUP_ZONE"
      return 0
    fi
  fi

  log "[BACKOFF] 双区均暂不可用，等待 120s 后重试"
  return 2
}

log "=== 双区错峰 Spot 守夜启动: $PRIMARY_ZONE <-> $BACKUP_ZONE ==="
if [ "${ONCE:-0}" = "1" ]; then
  check_once
  exit $?
fi

while true; do
  check_once
  rc=$?
  if [ "$rc" -eq 2 ]; then
    sleep 120
  else
    sleep "$CHECK_INTERVAL"
  fi
done

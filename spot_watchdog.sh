#!/usr/bin/env bash
# 双区错峰 Spot TPU 自动守夜 + 复活自动续训脚本（部署在 Always Free e2-micro 上，$0/月）
# 功能：
#   1. 优先检查主区 europe-west4-b 与备区 us-west1-c，任意一边在线(READY/CREATING/REPAIRING)则休眠，绝不双开
#   2. 两边都不在线时，按 UTC 错峰策略先试更空区域，失败则切另一区；均缺货退避 120s
#   3. 任一区域成功拉起/重建后，自动注入 ~/.hf_env 并通过 SSH 触发 GitHub 最新 startup_tpu.sh 实现全自动续训
# 用法: nohup bash ~/spot_watchdog.sh > ~/spot_watchdog.log 2>&1 < /dev/null &

set -u

# Optional external config file for open-source / multi-project reuse (never committed to git)
[ -f "$HOME/autopilot.env" ] && source "$HOME/autopilot.env"

PROJECT="${PROJECT:-tonton-518511}"
PRIMARY_NAME="${PRIMARY_NAME:-dundun-spot-v5e1-europewest4b}"
PRIMARY_ZONE="${PRIMARY_ZONE:-europe-west4-b}"
BACKUP_NAME="${BACKUP_NAME:-dundun-spot-v5e1-uswest1c}"
BACKUP_ZONE="${BACKUP_ZONE:-us-west1-c}"
ACCEL_TYPE="${ACCEL_TYPE:-v5litepod-1}"
RUNTIME_VER="${RUNTIME_VER:-v2-alpha-tpuv5-lite}"
CHECK_INTERVAL="${CHECK_INTERVAL:-60}"
LOG_FILE="${LOG_FILE:-$HOME/spot_watchdog.log}"
STARTUP_URL="${STARTUP_URL:-https://raw.githubusercontent.com/tonton-Ni/dunto-zh-scaling/main/startup_tpu.sh}"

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

wait_until_ready() {
  local name="$1" zone="$2"
  local attempt s
  for attempt in $(seq 1 40); do
    s=$(get_state "$name" "$zone")
    if [ "$s" = "READY" ]; then
      log "[STATE] $name @ $zone 已就绪 (READY)"
      return 0
    fi
    if [ "$s" = "PREEMPTED" ] || [ "$s" = "STOPPED" ] || [ "$s" = "MISSING" ] || [ "$s" = "TERMINATED" ]; then
      log "[STATE] $name @ $zone 在等待就绪期间异常退出 (state=$s)"
      return 1
    fi
    log "[STATE] 等待 $name @ $zone 就绪中 (state=$s, ${attempt}/40) ..."
    sleep 15
  done
  log "[STATE] 警告: $name @ $zone 超过 10 分钟仍未 READY (last=$s)"
  return 1
}

bootstrap_tpu() {
  local name="$1" zone="$2"
  if ! wait_until_ready "$name" "$zone"; then
    return 1
  fi
  log "[BOOTSTRAP] $name @ $zone 已 READY，开始注入密钥并引导续训 ..."
  local i
  for i in 1 2 3 4 5 6; do
    sleep 15
    if [ -f "$HOME/.hf_env" ]; then
      gcloud compute tpus tpu-vm scp "$HOME/.hf_env" "$name:~/.hf_env" \
        --project="$PROJECT" --zone="$zone" --quiet >> "$LOG_FILE" 2>&1 || true
    fi
    if gcloud compute tpus tpu-vm ssh "$name" \
      --project="$PROJECT" --zone="$zone" --quiet \
      --command="chmod 600 ~/.hf_env 2>/dev/null || true; curl -sSL $STARTUP_URL | bash" >> "$LOG_FILE" 2>&1; then
      log "[BOOTSTRAP] 成功在 $name @ $zone 拉起自动续训！"
      return 0
    fi
    log "[BOOTSTRAP] 第 $i/6 次 SSH 引导未就绪，15s 后重试 ..."
  done
  log "[BOOTSTRAP] 警告: 6 次尝试后未能自动 SSH 引导 $name @ $zone"
  return 1
}

is_alive() {
  local s="$1"
  [ "$s" = "READY" ] || [ "$s" = "CREATING" ] || [ "$s" = "REPAIRING" ] || [ "$s" = "STARTING" ]
}

LAST_P_STATE=""
LAST_B_STATE=""

check_once() {
  local p_state b_state
  p_state=$(get_state "$PRIMARY_NAME" "$PRIMARY_ZONE")
  b_state=$(get_state "$BACKUP_NAME" "$BACKUP_ZONE")

  # 0. 双在线熔断器：防止异常/手动操作导致双区同时计费
  if is_alive "$p_state" && is_alive "$b_state"; then
    log "[ALERT] 检测到双区同时在线! 主区=$p_state, 备区=$b_state -> 保留优先实例，自动清理重复机防双计费"
    local drop_name="$BACKUP_NAME" drop_zone="$BACKUP_ZONE"
    if [ "$p_state" != "READY" ] && [ "$b_state" = "READY" ]; then
      drop_name="$PRIMARY_NAME"; drop_zone="$PRIMARY_ZONE"
    fi
    gcloud compute tpus tpu-vm delete "$drop_name" --project="$PROJECT" --zone="$drop_zone" --quiet >> "$LOG_FILE" 2>&1 || true
    return 0
  fi

  if is_alive "$p_state"; then
    log "[OK] 主区在线: $PRIMARY_NAME @ $PRIMARY_ZONE ($p_state)，不双开"
    if [ "$p_state" = "READY" ] && [ -n "$LAST_P_STATE" ] && [ "$LAST_P_STATE" != "READY" ]; then
      log "[TRANSITION] 主区状态切换 $LAST_P_STATE -> READY，触发幂等引导 ..."
      bootstrap_tpu "$PRIMARY_NAME" "$PRIMARY_ZONE"
    fi
    LAST_P_STATE="$p_state"
    LAST_B_STATE="$b_state"
    return 0
  fi
  if is_alive "$b_state"; then
    log "[OK] 备区在线: $BACKUP_NAME @ $BACKUP_ZONE ($b_state)，不双开"
    if [ "$b_state" = "READY" ] && [ -n "$LAST_B_STATE" ] && [ "$LAST_B_STATE" != "READY" ]; then
      log "[TRANSITION] 备区状态切换 $LAST_B_STATE -> READY，触发幂等引导 ..."
      bootstrap_tpu "$BACKUP_NAME" "$BACKUP_ZONE"
    fi
    LAST_P_STATE="$p_state"
    LAST_B_STATE="$b_state"
    return 0
  fi
  LAST_P_STATE="$p_state"
  LAST_B_STATE="$b_state"

  # 1. 优先原地重启（保本地盘：零重装依赖、零重下 .bin、回滚损耗最小）
  if [ "$p_state" = "STOPPED" ] || [ "$p_state" = "PREEMPTED" ]; then
    log "[RECOVER] 优先尝试原地重启主区 $PRIMARY_NAME @ $PRIMARY_ZONE (state=$p_state) ..."
    if try_start_or_create "$PRIMARY_NAME" "$PRIMARY_ZONE" "$p_state"; then
      log "[RECOVERED] 主区已原地重启: $PRIMARY_NAME @ $PRIMARY_ZONE"
      bootstrap_tpu "$PRIMARY_NAME" "$PRIMARY_ZONE"
      return 0
    fi
    log "[WARN] 主区原地重启失败，转入 UTC 错峰策略 ..."
  fi
  if [ "$b_state" = "STOPPED" ] || [ "$b_state" = "PREEMPTED" ]; then
    log "[RECOVER] 优先尝试原地重启备区 $BACKUP_NAME @ $BACKUP_ZONE (state=$b_state) ..."
    if try_start_or_create "$BACKUP_NAME" "$BACKUP_ZONE" "$b_state"; then
      log "[RECOVERED] 备区已原地重启: $BACKUP_NAME @ $BACKUP_ZONE"
      bootstrap_tpu "$BACKUP_NAME" "$BACKUP_ZONE"
      return 0
    fi
    log "[WARN] 备区原地重启失败，转入 UTC 错峰策略 ..."
  fi

  # 2. 原地重启均不可用时，再按 UTC 时区错峰新建（冬令时避开当地 09:00-18:00 上班高峰）
  local hour
  hour=$((10#$(date -u +%H)))
  if [ "$hour" -ge 8 ] && [ "$hour" -lt 17 ]; then
    # UTC 08-16 (北京 16-01): 欧洲白天高峰(09-18 CET)，美西凌晨最空(00-09 PST)
    log "[WARN] 双区均不在线，按错峰策略(UTC ${hour}h)先试北美 $BACKUP_ZONE ..."
    if try_start_or_create "$BACKUP_NAME" "$BACKUP_ZONE" "$b_state"; then
      log "[RECOVERED] 北美区已拉起: $BACKUP_NAME @ $BACKUP_ZONE"
      bootstrap_tpu "$BACKUP_NAME" "$BACKUP_ZONE"
      return 0
    fi
    log "[WARN] 北美失败，切换欧洲 $PRIMARY_ZONE ..."
    if try_start_or_create "$PRIMARY_NAME" "$PRIMARY_ZONE" "$p_state"; then
      log "[RECOVERED] 欧洲区已拉起: $PRIMARY_NAME @ $PRIMARY_ZONE"
      bootstrap_tpu "$PRIMARY_NAME" "$PRIMARY_ZONE"
      return 0
    fi
  else
    # UTC 17-07 (北京 01-16): 欧洲晚间/凌晨最空(18-09 CET)，优先 europe-west4-b
    log "[WARN] 双区均不在线，按错峰策略(UTC ${hour}h)先试欧洲 $PRIMARY_ZONE ..."
    if try_start_or_create "$PRIMARY_NAME" "$PRIMARY_ZONE" "$p_state"; then
      log "[RECOVERED] 欧洲区已拉起: $PRIMARY_NAME @ $PRIMARY_ZONE"
      bootstrap_tpu "$PRIMARY_NAME" "$PRIMARY_ZONE"
      return 0
    fi
    log "[WARN] 欧洲失败，切换北美 $BACKUP_ZONE ..."
    if try_start_or_create "$BACKUP_NAME" "$BACKUP_ZONE" "$b_state"; then
      log "[RECOVERED] 北美区已拉起: $BACKUP_NAME @ $BACKUP_ZONE"
      bootstrap_tpu "$BACKUP_NAME" "$BACKUP_ZONE"
      return 0
    fi
  fi

  log "[BACKOFF] 双区均暂不可用，等待 120s 后重试"
  return 2
}

log "=== 双区错峰 Spot 守夜+自动续训启动: $PRIMARY_ZONE <-> $BACKUP_ZONE ==="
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

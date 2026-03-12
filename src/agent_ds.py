"""
Phase C: AI Optimization Agent for MCH-ALPHA-01
================================================
Architecture:
  Perception  → read current machine state + external constraints
  Reasoning   → DeepSeek (via 天牛云) with tool calling (CoT logged)
  Action      → set_* tools issue PLC commands
  Guardrail   → Python hard-limit layer intercepts every command before execution
"""

import json
import time
import logging
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import Optional
import openai  # 改用 openai 库

# ─────────────────────────────────────────────────────────────
# 0.  Logging — Chain-of-Thought trace goes to agent_trace.log
# ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("agent_trace.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("agent")


# ─────────────────────────────────────────────────────────────
# 1.  Physical limits (from Appendix spec)
# ─────────────────────────────────────────────────────────────
LIMITS = {
    "spindle_rpm":      {"min": 500,  "nominal": 3600, "max_safe": 4200, "emergency": 4500},
    "feed_rate":        {"min": 50,   "nominal": 300,  "max_safe": 550,  "emergency": 600},
    "coolant_pressure": {"min": 20,   "nominal": 75,   "max_safe": 100,  "emergency": 100},
    "power_draw":       {"min": 800,  "nominal": 1200, "max_safe": 2500, "emergency": 3000},
}

HEALTH_STATES = {
    "OPTIMAL":  (0.85, 1.00),
    "CAUTION":  (0.60, 0.85),
    "WARNING":  (0.30, 0.60),
    "CRITICAL": (0.00, 0.30),
}


# ─────────────────────────────────────────────────────────────
# 2.  Machine state dataclass
# ─────────────────────────────────────────────────────────────
@dataclass
class MachineState:
    timestamp: str
    health_score: float
    health_state: str
    vibration_rms: float
    temperature_c: float
    power_draw_w: float
    spindle_rpm: float
    feed_rate: float
    coolant_pressure: float
    energy_tariff: str       # "High" | "Low"
    production_backlog: str  # "High" | "Low"


# ─────────────────────────────────────────────────────────────
# 3.  Guardrail layer  ← AI cannot bypass this
# ─────────────────────────────────────────────────────────────
class GuardrailViolation(Exception):
    pass


def guardrail_clip(param: str, value: float) -> tuple[float, list[str]]:
    """
    Returns (clipped_value, list_of_warnings).
    Raises GuardrailViolation only if value exceeds the emergency limit.
    """
    lim = LIMITS[param]
    warnings = []

    if value > lim["emergency"]:
        raise GuardrailViolation(
            f"[GUARDRAIL BLOCK] {param}={value} exceeds emergency limit {lim['emergency']}"
        )
    if value > lim["max_safe"]:
        clipped = lim["max_safe"]
        warnings.append(
            f"[GUARDRAIL CLIP] {param} {value} → {clipped} (above max_safe)"
        )
        value = clipped
    if value < lim["min"]:
        clipped = lim["min"]
        warnings.append(
            f"[GUARDRAIL CLIP] {param} {value} → {clipped} (below min)"
        )
        value = clipped

    return value, warnings


def apply_physical_rules(state: MachineState, commands: dict) -> tuple[dict, list[str]]:
    """
    Enforce operational correlation rules from the spec:
      - Temp > 85°C  → feed_rate must drop ≥ 20 %
      - Vibration RMS in warning zone → RPM must be < 3 000
      - Health CRITICAL → emergency stop
    """
    notes = []

    # Rule 1: CRITICAL health → emergency stop
    if state.health_state == "CRITICAL":
        notes.append("[RULE] CRITICAL health state → EMERGENCY STOP issued")
        return {"emergency_stop": True}, notes

    # Rule 2: Temperature > 85°C → reduce feed rate by at least 20 %
    if state.temperature_c > 85:
        max_allowed_feed = state.feed_rate * 0.80
        if commands.get("feed_rate", state.feed_rate) > max_allowed_feed:
            commands["feed_rate"] = max_allowed_feed
            notes.append(
                f"[RULE] Temp {state.temperature_c:.1f}°C > 85 → "
                f"feed_rate capped at {max_allowed_feed:.0f} mm/min"
            )

    # Rule 3: Vibration in WARNING zone → RPM < 3 000
    if state.vibration_rms >= 12.0:
        if commands.get("spindle_rpm", state.spindle_rpm) >= 3000:
            commands["spindle_rpm"] = 2900
            notes.append(
                f"[RULE] Vibration {state.vibration_rms:.1f} RMS ≥ 12 → "
                f"spindle_rpm forced to 2 900"
            )

    return commands, notes


# ─────────────────────────────────────────────────────────────
# 4.  Tool implementations  (simulated PLC interface)
# ─────────────────────────────────────────────────────────────
class PLCInterface:
    """Simulates the machine PLC.  Replace with real driver in production."""

    def __init__(self, initial_state: MachineState):
        self.state = initial_state

    # ── Perception tools ────────────────────────────────────
    def get_machine_state(self) -> dict:
        return asdict(self.state)

    def get_external_constraints(self) -> dict:
        return {
            "energy_tariff":      self.state.energy_tariff,
            "production_backlog": self.state.production_backlog,
            "timestamp":          self.state.timestamp,
        }

    # ── Action tools (all pass through guardrail) ───────────
    def set_spindle_rpm(self, value: float) -> dict:
        value, warns = guardrail_clip("spindle_rpm", value)
        for w in warns:
            log.warning(w)
        self.state.spindle_rpm = value
        log.info(f"[PLC] spindle_rpm set to {value}")
        return {"status": "ok", "spindle_rpm": value, "guardrail_warnings": warns}

    def set_feed_rate(self, value: float) -> dict:
        value, warns = guardrail_clip("feed_rate", value)
        for w in warns:
            log.warning(w)
        self.state.feed_rate = value
        log.info(f"[PLC] feed_rate set to {value}")
        return {"status": "ok", "feed_rate": value, "guardrail_warnings": warns}

    def set_coolant_pressure(self, value: float) -> dict:
        value, warns = guardrail_clip("coolant_pressure", value)
        for w in warns:
            log.warning(w)
        self.state.coolant_pressure = value
        log.info(f"[PLC] coolant_pressure set to {value}")
        return {"status": "ok", "coolant_pressure": value, "guardrail_warnings": warns}

    def trigger_emergency_stop(self) -> dict:
        log.critical("[PLC] ⚠️  EMERGENCY STOP TRIGGERED")
        self.state.spindle_rpm = 0
        self.state.feed_rate = 0
        return {"status": "emergency_stop", "message": "Machine halted. Maintenance required."}


# ─────────────────────────────────────────────────────────────
# 5.  Tool schema for DeepSeek (OpenAI format)
# ─────────────────────────────────────────────────────────────
# 原始工具定义（Anthropic 风格）
ANTHROPIC_TOOLS = [
    {
        "name": "get_machine_state",
        "description": (
            "Read the current machine sensor readings and health score. "
            "Returns: health_score, health_state, vibration_rms, temperature_c, "
            "power_draw_w, spindle_rpm, feed_rate, coolant_pressure."
        ),
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_external_constraints",
        "description": (
            "Read current external business constraints: "
            "energy_tariff (High/Low) and production_backlog (High/Low)."
        ),
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "set_spindle_rpm",
        "description": (
            "Set the spindle speed in RPM. "
            "Safe range: 500–4200 RPM. Nominal: 3600. "
            "Running at 2800 RPM saves 15% energy with only 10% throughput loss."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "value": {"type": "number", "description": "Target spindle speed in RPM"}
            },
            "required": ["value"],
        },
    },
    {
        "name": "set_feed_rate",
        "description": (
            "Set the feed rate in mm/min. "
            "Safe range: 50–550 mm/min. Nominal: 300. "
            "Must reduce by 20% if temperature exceeds 85°C."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "value": {"type": "number", "description": "Target feed rate in mm/min"}
            },
            "required": ["value"],
        },
    },
    {
        "name": "set_coolant_pressure",
        "description": (
            "Set the coolant pressure as a percentage (20–100%). Nominal: 75%."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "value": {"type": "number", "description": "Coolant pressure percentage"}
            },
            "required": ["value"],
        },
    },
    {
        "name": "trigger_emergency_stop",
        "description": (
            "Immediately halt the machine. Use ONLY when health_state is CRITICAL "
            "or sensor readings exceed emergency thresholds."
        ),
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
]

# 转换为 OpenAI 工具格式
def convert_to_openai_tools(anthropic_tools):
    openai_tools = []
    for tool in anthropic_tools:
        openai_tools.append({
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["input_schema"],  # 直接复用 input_schema
            }
        })
    return openai_tools

TOOLS = convert_to_openai_tools(ANTHROPIC_TOOLS)


# ─────────────────────────────────────────────────────────────
# 6.  Agent system prompt
# ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an autonomous optimization agent for CNC machine MCH-ALPHA-01.

Your decision loop:
1. ALWAYS start by calling get_machine_state() AND get_external_constraints().
2. Reason step-by-step about the trade-offs (show your thinking in plain text before acting).
3. Issue set_* commands to optimize the machine.
4. After all commands, write a brief summary of what you did and why.

Physical rules you MUST follow (a safety layer also enforces these):
- Health CRITICAL (score < 0.30): call trigger_emergency_stop() immediately.
- Health WARNING  (score 0.30–0.59): spindle_rpm MUST be < 3000.
- Health CAUTION  (score 0.60–0.84): reduce RPM by 10–15%, check coolant.
- Temperature > 85°C: reduce feed_rate by at least 20%.
- Vibration RMS > 20: call trigger_emergency_stop().

Energy / production trade-off guidelines:
- Energy HIGH + Backlog LOW  → prioritize energy saving (run at 2800 RPM).
- Energy HIGH + Backlog HIGH → balance: moderate RPM (~3200), avoid peak power.
- Energy LOW  + Backlog HIGH → maximize throughput (run at nominal or above).
- Energy LOW  + Backlog LOW  → maintain nominal, focus on machine health.

Always explain your reasoning BEFORE calling tools. Think aloud."""


# ─────────────────────────────────────────────────────────────
# 7.  Agent runner
# ─────────────────────────────────────────────────────────────
class FactoryAgent:
    def __init__(self, plc: PLCInterface):
        self.plc = plc
        # 天牛云配置（请根据实际情况调整 base_url）
        self.client = openai.OpenAI(
            api_key="sk-662b8df89f8445929e32930d06a21abe",
            base_url="https://api.deepseek.com/v1"   # 示例地址，请替换为真实天牛云 endpoint
        )
        self.tool_dispatch = {
            "get_machine_state":       lambda _: self.plc.get_machine_state(),
            "get_external_constraints": lambda _: self.plc.get_external_constraints(),
            "set_spindle_rpm":         lambda inp: self.plc.set_spindle_rpm(inp["value"]),
            "set_feed_rate":           lambda inp: self.plc.set_feed_rate(inp["value"]),
            "set_coolant_pressure":    lambda inp: self.plc.set_coolant_pressure(inp["value"]),
            "trigger_emergency_stop":  lambda _: self.plc.trigger_emergency_stop(),
        }

    def _execute_tool(self, name: str, arguments: dict) -> str:
        log.info(f"[TOOL CALL] {name}({json.dumps(arguments)})")
        try:
            # Pre-action physical rules check for set_* commands
            if name in ("set_spindle_rpm", "set_feed_rate", "set_coolant_pressure"):
                corrected, rule_notes = apply_physical_rules(
                    self.plc.state, {name.replace("set_", ""): arguments.get("value", 0)}
                )
                for note in rule_notes:
                    log.warning(note)
                # Emergency stop triggered by rules
                if corrected.get("emergency_stop"):
                    result = self.plc.trigger_emergency_stop()
                    log.info(f"[TOOL RESULT] {json.dumps(result)}")
                    return json.dumps(result)
                # Apply corrected value if rules changed it
                param = name.replace("set_", "")
                if param in corrected:
                    arguments["value"] = corrected[param]

            result = self.tool_dispatch[name](arguments)
            log.info(f"[TOOL RESULT] {json.dumps(result)}")
            return json.dumps(result)
        except GuardrailViolation as e:
            log.error(str(e))
            return json.dumps({"status": "blocked", "reason": str(e)})
        except Exception as e:
            log.error(f"[TOOL ERROR] {name}: {e}")
            return json.dumps({"status": "error", "reason": str(e)})

    def run(self, scenario_description: str = "") -> str:
        """
        Run one decision cycle.
        Returns the agent's final text summary.
        """
        log.info("=" * 60)
        log.info(f"[AGENT START] {datetime.now().isoformat()}")
        if scenario_description:
            log.info(f"[SCENARIO] {scenario_description}")
        log.info("=" * 60)

        # 构建消息历史，包含系统提示
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Optimize MCH-ALPHA-01 now. {scenario_description}\n"
                    "Start by reading the machine state and constraints, "
                    "then reason about the best parameter settings."
                ),
            }
        ]

        # Agentic loop
        max_iterations = 10
        for iteration in range(max_iterations):
            log.info(f"[ITERATION {iteration + 1}]")

            response = self.client.chat.completions.create(
                model="deepseek-chat",  # 根据天牛云支持的模型名称调整
                max_tokens=1024,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
            )

            # 获取助手回复
            assistant_message = response.choices[0].message
            content = assistant_message.content or ""
            tool_calls = assistant_message.tool_calls or []

            # 记录推理内容
            if content.strip():
                log.info(f"[AGENT REASONING]\n{content}")

            # 将完整的助手消息添加到历史（包含 tool_calls 字段）
            assistant_dict = {
                "role": "assistant",
                "content": content
            }
            if tool_calls:
                # 将 tool_calls 转换为可序列化的字典列表
                assistant_dict["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments
                        }
                    }
                    for tc in tool_calls
                ]
            messages.append(assistant_dict)

            # 如果没有工具调用，结束
            if not tool_calls:
                log.info(f"[AGENT DONE] {content}")
                return content

            # 处理工具调用
            tool_results = []
            for tool_call in tool_calls:
                func_name = tool_call.function.name
                func_args = json.loads(tool_call.function.arguments)
                result_str = self._execute_tool(func_name, func_args)
                tool_results.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result_str,
                })

            # 将工具结果追加到历史
            messages.extend(tool_results)

        log.warning("[AGENT] Max iterations reached.")
        return "Max iterations reached — partial optimisation applied."


# ─────────────────────────────────────────────────────────────
# 8.  Scenario runner helper
# ─────────────────────────────────────────────────────────────
def run_scenario(name: str, state: MachineState):
    log.info(f"\n{'#'*60}\n# SCENARIO: {name}\n{'#'*60}")
    plc   = PLCInterface(state)
    agent = FactoryAgent(plc)
    summary = agent.run(scenario_description=name)
    print(f"\n[RESULT] {name}\n{summary}\n")
    return summary


# ─────────────────────────────────────────────────────────────
# 9.  Demo scenarios
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # ── Scenario A: High energy tariff + High backlog (key trade-off) ──
    run_scenario(
        "High Energy Tariff + High Production Backlog",
        MachineState(
            timestamp=datetime.now().isoformat(),
            health_score=0.72,
            health_state="CAUTION",
            vibration_rms=8.5,
            temperature_c=78.0,
            power_draw_w=2100.0,
            spindle_rpm=3600.0,
            feed_rate=300.0,
            coolant_pressure=75.0,
            energy_tariff="High",
            production_backlog="High",
        ),
    )

    # ── Scenario B: WARNING health state ──
    run_scenario(
        "Machine in WARNING State — Vibration Spike",
        MachineState(
            timestamp=datetime.now().isoformat(),
            health_score=0.45,
            health_state="WARNING",
            vibration_rms=15.2,
            temperature_c=91.0,
            power_draw_w=2300.0,
            spindle_rpm=3600.0,
            feed_rate=300.0,
            coolant_pressure=60.0,
            energy_tariff="Low",
            production_backlog="High",
        ),
    )

    # ── Scenario C: Low energy + Low backlog (efficiency mode) ──
    run_scenario(
        "Low Energy Tariff + Low Production Backlog",
        MachineState(
            timestamp=datetime.now().isoformat(),
            health_score=0.93,
            health_state="OPTIMAL",
            vibration_rms=3.2,
            temperature_c=65.0,
            power_draw_w=1200.0,
            spindle_rpm=3600.0,
            feed_rate=300.0,
            coolant_pressure=75.0,
            energy_tariff="Low",
            production_backlog="Low",
        ),
    )

    # ── Scenario D: CRITICAL health → emergency stop ──
    run_scenario(
        "CRITICAL Health State — Emergency Stop Required",
        MachineState(
            timestamp=datetime.now().isoformat(),
            health_score=0.18,
            health_state="CRITICAL",
            vibration_rms=24.5,
            temperature_c=110.0,
            power_draw_w=2800.0,
            spindle_rpm=3600.0,
            feed_rate=300.0,
            coolant_pressure=40.0,
            energy_tariff="High",
            production_backlog="Low",
        ),
    )
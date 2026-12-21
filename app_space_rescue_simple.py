"""Thermodynamics Virtual Lab: Streamlit version of Matthew's MATLAB app."""

from __future__ import annotations

import json
import base64
from html import escape

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components


st.set_page_config(
    page_title="Thermodynamics Virtual Lab",
    page_icon="🌡️",
    layout="wide",
)

R_AIR = 287.0  # J/(kg K), dry air near ordinary temperatures
CP_AIR = 1005.0  # J/(kg K), treated as constant over this teaching-model range
CV_AIR = CP_AIR - R_AIR  # J/(kg K); keeps cp - cv = R for the ideal-gas balance
PISTON_AREA = 0.10  # m^2; same illustrative area as the MATLAB model

MISSIONS = {
    "Safe Expansion": {
        "description": "Expand to at least 0.19 m³ without exceeding 580 K.",
        "target_volume": 0.19,
        "max_temperature": 580.0,
        "default_pressure": 200.0,
        "default_rate": 1000.0,
    },
    "Cooling Contraction": {
        "description": "Contract to 0.085 m³ or less while staying above 250 K.",
        "target_volume": 0.085,
        "min_temperature": 250.0,
        "default_pressure": 200.0,
        "default_rate": -150.0,
    },
    "High-Pressure Expansion": {
        "description": "At 300 kPa or higher, expand to at least 0.14 m³ without exceeding 450 K.",
        "target_volume": 0.14,
        "max_temperature": 450.0,
        "min_pressure": 300.0,
        "default_pressure": 300.0,
        "default_rate": 1000.0,
    },
    "Energy-Smart Expansion": {
        "description": "Expand to at least 0.14 m³ using no more than 40 kJ of heat, while staying at or below 450 K.",
        "target_volume": 0.14,
        "max_temperature": 450.0,
        "max_heat_kj": 40.0,
        "default_pressure": 200.0,
        "default_rate": 500.0,
    },
}

APPLICATIONS = {
    "Robotics: pneumatic actuator": {
        "summary": (
            "Compressed air pushes a piston and rod to move a robot joint, gripper, "
            "or fixture. The piston stroke converts gas pressure into linear motion."
        ),
        "defaults": {"pressure": 300.0, "volume": 0.010, "temperature": 300.0, "rate": 250.0, "duration": 8.0},
        "model_note": (
            "Real pneumatic actuators usually receive flowing compressed air. "
            "This lab instead models a fixed mass of air in a constant-pressure (isobaric) process."
        ),
    },
    "Automotive: combustion engine": {
        "summary": (
            "Hot combustion gases expand in a cylinder and push the piston, "
            "turning the crankshaft."
        ),
        "defaults": {"pressure": 500.0, "volume": 0.001, "temperature": 450.0, "rate": 80.0, "duration": 2.0},
        "model_note": (
            "An engine has combustion, moving boundaries, changing pressure, and "
            "mass exchange. The lab is a simplified heating and expansion illustration, "
            "not an engine-cycle prediction."
        ),
    },
    "Compressed-air system: piston compressor": {
        "summary": (
            "A reciprocating compressor uses a piston to reduce a chamber's volume "
            "and raise the gas pressure before delivery to a receiver tank."
        ),
        "defaults": {"pressure": 150.0, "volume": 0.012, "temperature": 300.0, "rate": -120.0, "duration": 5.0},
        "model_note": (
            "A compressor requires shaft work and a changing-pressure compression model. "
            "This app keeps system pressure constant, so use this example to explore piston-cylinder "
            "states rather than to size a compressor."
        ),
    },
}


APPLICATION_DETAILS = {
    "robot": {
        "title": "Pneumatic gripper in a robot work cell",
        "why": "Compressed air moves a piston; a mechanical linkage turns that motion into opening or closing gripper jaws. This is how a robot can hold parts during assembly or packaging.",
        "connection": "In this lab, a fixed mass of air is heated or cooled in a constant-pressure (isobaric) process. The air temperature and volume change, moving the piston; the illustrated linkage then moves the jaws. Increasing heat input or run time increases the displacement; cooling reverses it.",
        "limit": "An actual pneumatic gripper is normally actuated by valves admitting and exhausting compressed air. The lab uses heating and cooling of trapped air as an analogy for piston displacement. It does not predict grip force, contact, or a real robot trajectory.",
        "try": "Run the default case, then halve the heat rate. Compare piston displacement, final volume, and boundary work in the two runs.",
        "source": "https://www.festo.com/us/en/c/products/grippers-id_pim227",
        "source_name": "Festo: pneumatic grippers",
    },
    "engine": {
        "title": "Engine cylinder, connecting rod, and crankshaft",
        "why": "During an engine power stroke, hot gases expand and push a piston. The connecting rod transmits that motion to the crankshaft, producing rotation and useful work.",
        "connection": "The cutaway ties gas volume to piston position and solves a slider-crank linkage for the corresponding crank position. Positive boundary work shows energy transferred from the expanding gas to the moving boundary. Playback follows one segment, rather than repeating a complete engine cycle.",
        "limit": "The model adds heat to ideal air in a constant-pressure (isobaric) process. A real engine has combustion, changing pressure, valve events, and several strokes. Its power stroke commonly includes falling gas temperature and pressure, so this lab is a visual analogy for heat input and piston work, not an engine power or efficiency prediction.",
        "try": "Double the heat rate while keeping run time fixed. Compare heat input, final volume, and boundary work. The extra motion represents greater expansion in this simplified model.",
        "source": "https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/engine-mechanical-operation/",
        "source_name": "NASA Glenn: engine mechanical operation",
    },
    "compressor": {
        "title": "Piston compressor with motor and receiver tank",
        "why": "A real piston compressor uses motor work to reduce a cylinder's air volume and raise its pressure. The compressed air can then be discharged into a receiver for tools and other equipment.",
        "connection": "The default lab case removes heat from a fixed mass of air in a constant-pressure (isobaric) process. The gas contracts and the piston moves. Negative boundary work means the surroundings do work on the gas during this contraction.",
        "limit": "Cooling contraction in a constant-pressure process is not a compressor pressure-rise model. The motor, pipe, and tank provide machine context; the motor stays inactive, the tank gauge has no predicted value, and no delivery flow or tank filling is simulated. A real compressor needs a changing-pressure model with shaft input and valve flow.",
        "try": "Change the cooling rate from −120 W to −240 W. Compare the contraction and negative boundary work; system pressure remains fixed because the lab models an isobaric process.",
        "source": "https://www.atlascopco.com/en-us/compressors/wiki/compressed-air-articles/piston-compressors",
        "source_name": "Atlas Copco: piston compressor guide",
    },
}
for _application, _scene in zip(APPLICATIONS.values(), ("robot", "engine", "compressor")):
    _application["scene"] = _scene


def explain_application(app_info: dict) -> None:
    details = APPLICATION_DETAILS[app_info["scene"]]
    st.subheader(details["title"])
    st.markdown("**Why it applies:** " + details["why"])
    st.markdown("**What your simulation shows:** " + details["connection"])
    st.info(details["limit"])
    st.markdown("**Try this comparison:** " + details["try"])
    st.markdown(f"Learn about the real device: [{details['source_name']}]({details['source']})")


CAMPAIGN = {
    "Safe Expansion": {
        "badge": "Heat Guardian", "icon": "♨", "color": "#ffb585",
        "brief": "Bring the test cylinder online. Expand the gas while protecting the rig from overheating.",
        "hint": "For this fixed-mass ideal gas at constant pressure, V/T stays constant. Estimate the temperature needed for the target volume, then adjust the total heat input.",
    },
    "Cooling Contraction": {
        "badge": "Cryo Specialist", "icon": "❄", "color": "#8ed5ff",
        "brief": "Recover the cooling module. Contract the gas without crossing the minimum operating temperature.",
        "hint": "Negative heat rate removes energy. Check T₂/T₁ = V₂/V₁, and balance cooling rate with run time so the gas stays above the temperature floor.",
    },
    "High-Pressure Expansion": {
        "badge": "Pressure Pilot", "icon": "◈", "color": "#b8a4ff",
        "brief": "Qualify the pressure module. Meet the pressure requirement, then deliver a controlled expansion.",
        "hint": "Check the minimum starting pressure first. Higher pressure at the same starting volume and temperature means more gas mass, so the same heat input produces a smaller temperature rise.",
    },
    "Energy-Smart Expansion": {
        "badge": "Energy Strategist", "icon": "ϟ", "color": "#8ce8c2",
        "brief": "Finish the efficiency trial. Achieve the required expansion with limited heat and temperature.",
        "hint": "Heat input is heat rate × run time. More heating is not always better: aim for enough expansion while respecting both the temperature ceiling and energy budget.",
    },
}


RESCUE_SYSTEMS = {
    "Safe Expansion": {"title": "Restart life support", "system": "LIFE SUPPORT", "icon": "◉", "brief": "The crew needs air. Make the gas expand without getting too hot to repair life support.", "win": "Life support restored. The crew can breathe easy. Nice work, Commander."},
    "Cooling Contraction": {"title": "Cool the reactor", "system": "REACTOR COOLING", "icon": "❄", "brief": "The reactor needs cooling. Cool the gas until it takes up less space, but do not let it get too cold.", "win": "Reactor cooling is back. The engine room is no longer a sauna."},
    "High-Pressure Expansion": {"title": "Release the docking clamps", "system": "DOCK RELEASE", "icon": "⛓", "brief": "The ship is stuck to the station. Use high-pressure gas to test the device that releases the clamps.", "win": "Clamps released. Aurora is free of the station. One step closer to home."},
    "Energy-Smart Expansion": {"title": "Charge the jump drive", "system": "JUMP DRIVE", "icon": "ϟ", "brief": "The ship needs energy for the trip home. Expand the gas using only a limited amount of heat.", "win": "Jump drive charged. That was a clean use of the energy budget."},
}


def launch_rescue() -> None:
    if campaign_count() == len(MISSIONS):
        st.session_state.ship_launched = True
        st.session_state.rescue_replay_count = st.session_state.get("rescue_replay_count", 0) + 1


def show_rescue_ship() -> None:
    wins = st.session_state.get("mission_wins", {})
    ready = campaign_count() == len(MISSIONS)
    launched = ready and st.session_state.get("ship_launched", False)
    windows = []
    for i, (name, meta) in enumerate(RESCUE_SYSTEMS.items()):
        x = 270 + i * 78
        online = name in wins
        color = "#7af5d1" if online else "#654f69"
        windows.append(f'<rect x="{x}" y="144" width="57" height="42" rx="9" fill="{color}" fill-opacity="{0.8 if online else 0.25}" stroke="{color}"/><text x="{x+28}" y="171" text-anchor="middle" font-size="14" fill="{color if not online else "#123c39"}">{"✓" if online else "·"}</text>')
    stars = ''.join(f'<circle cx="{(i*137+37)%1000}" cy="{(i*79+17)%310}" r="{1+i%3*.4}" fill="#c2dbff" opacity="{.2+(i%5)*.12}"/>' for i in range(65))
    status = "JUMP AUTHORIZED" if ready else "STRANDED / AWAITING REPAIRS"
    html = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>
*{box-sizing:border-box}body{margin:0;background:#080f20;color:#dcecff;font-family:system-ui,sans-serif}.space{position:relative;border:1px solid #5c5787;border-radius:20px;overflow:hidden;background:radial-gradient(ellipse at 65% 45%,#34315b,#0a142a 65%)}svg{width:100%;display:block}text{font-family:system-ui,sans-serif}.hud{position:absolute;inset:18px 22px auto;display:flex;justify-content:space-between;gap:12px;font-size:10px;letter-spacing:.12em;color:#b4c8e5}.outcome{position:absolute;inset:28% 8% auto;text-align:center;opacity:0;pointer-events:none}.outcome h2{font-size:clamp(23px,4vw,40px);color:#a6ffde;margin:0 0 10px}.outcome p{color:#c0d5ee;font-size:14px;margin:0}.launched .ship{animation:escape 4.5s cubic-bezier(.45,0,.9,.4) forwards}.launched .outcome{animation:arrival 1s 4.5s forwards}.flame{opacity:0}.ready .flame{opacity:1}.launched .flame{transform:scaleX(1.8);transform-box:fill-box;transform-origin:right center}.statusline{padding:12px 20px;border-top:1px solid #2e4161;font-size:12px;color:#b9cee6;background:#101d31}
@keyframes escape{0%,15%{transform:translateX(0)}100%{transform:translateX(1100px)}}@keyframes arrival{to{opacity:1}}@media(prefers-reduced-motion:reduce){.launched .ship{animation:none;opacity:0}.launched .outcome{animation:none;opacity:1}}
</style><main class="space __CLASSES__" data-replay="__REPLAY__"><div class="hud"><span>AURORA / RESCUE TELEMETRY</span><span>__STATUS__</span></div><svg viewBox="0 0 1000 310" role="img" aria-label="Aurora spacecraft. Four system windows light up as missions are cleared."><defs><linearGradient id="hull" x2="0" y2="1"><stop stop-color="#d5e6f5"/><stop offset=".5" stop-color="#7d95bb"/><stop offset="1" stop-color="#344866"/></linearGradient><linearGradient id="fire"><stop stop-color="#67a9ff00"/><stop offset=".5" stop-color="#79e8ff"/><stop offset="1" stop-color="#fff6c3"/></linearGradient><radialGradient id="planet"><stop stop-color="#305484"/><stop offset="1" stop-color="#0a162b"/></radialGradient></defs>__STARS__<circle cx="940" cy="240" r="140" fill="url(#planet)" stroke="#44709955"/><path d="M815 220Q933 138 1000 220M818 290Q939 215 1004 265" fill="none" stroke="#5598ad33" stroke-width="12"/><g class="ship"><path d="M225 145L95 165L225 186Z" fill="url(#fire)" class="flame"/><path d="M306 126L365 72L418 126M306 203L365 252L418 203" fill="#53669a" stroke="#9eafd8" stroke-width="2"/><rect x="218" y="134" width="51" height="63" rx="8" fill="#3b5473" stroke="#a4bdd5"/><path d="M250 125H545Q610 126 658 165Q610 205 545 205H250Z" fill="url(#hull)" stroke="#c5d6e9" stroke-width="2"/><path d="M584 137Q616 144 638 165Q616 185 584 193Z" fill="#183e58" stroke="#71d8f0" stroke-width="2"/>__WINDOWS__<text x="415" y="224" fill="#c9dbed" font-size="11" letter-spacing="5" text-anchor="middle">A U R O R A</text><line x1="270" y1="193" x2="562" y2="193" stroke="#293e60" stroke-width="2"/></g></svg><div class="outcome" role="status"><h2>Jump complete. Crew rescued.</h2><p>You brought Aurora home, Commander.</p></div><div class="statusline">__FOOTER__</div></main></html>'''
    html = html.replace("__CLASSES__", ("ready " if ready else "") + ("launched" if launched else ""))
    html = html.replace("__REPLAY__", str(st.session_state.get("rescue_replay_count", 0)))
    html = html.replace("__STATUS__", status).replace("__STARS__", stars).replace("__WINDOWS__", ''.join(windows))
    footer = "All systems online. Launch Aurora to complete the rescue." if ready else f"{campaign_count()} / 4 systems online. Each cleared mission restores one ship system."
    if launched:
        footer = "Rescue complete · 4 systems restored · Mission Commander earned"
    html = html.replace("__FOOTER__", footer)
    components.html(html, height=405, scrolling=True)


def rescue_checks(result: dict, mission: dict) -> list[tuple[str, bool, str]]:
    name = mission["name"]
    v, t = float(result["volume"][-1]), float(result["temperature"][-1])
    q, rate = float(result["heat_j"] / 1000), float(result["heat_rate_w"])
    checks = []
    if name == "Cooling Contraction":
        checks += [(f"Volume: {v:.4f} m³ — need 0.0850 m³ or less", v <= .085, "The gas still takes up too much space. Try a more negative cooling rate or a longer run. Keep the temperature at 250 K or higher."),
                   (f"Temperature: {t:.2f} K — need 250 K or more", t >= 250, "Too cold. Run for less time or use a cooling rate closer to zero. You can also start warmer."),
                   ("Cooling input selected", rate < 0, "Set the heat rate below zero to cool the gas.")]
    else:
        target, cap = (.19, 580.) if name == "Safe Expansion" else (.14, 450.)
        checks += [(f"Volume: {v:.4f} m³ — need {target:.4f} m³ or more", v >= target, "The gas needs more space. Try more heat or time, but watch the temperature and any heat limit. You can also adjust the starting values."),
                   (f"Temperature: {t:.2f} K — need {cap:.0f} K or less", t <= cap, "Too hot. Try a lower heating rate, a shorter run, or a lower starting temperature.")]
        if name == "Safe Expansion":
            checks.append(("Heating input selected", rate > 0, "Enter a heating/cooling rate above zero to add heat."))
        if name == "High-Pressure Expansion":
            p = float(result["initial_pressure_kpa"])
            checks.append((f"Absolute system pressure: {p:.1f} kPa — need 300 kPa or more", p >= 300, "Raise the selected absolute system pressure to at least 300 kPa."))
        if name == "Energy-Smart Expansion":
            checks += [(f"Heat added: {q:.2f} kJ — need more than 0, up to 40 kJ", 0 < q <= 40, "Add some heat, but no more than 40 kJ. Try a lower heating rate or a shorter run if you went over."),
                       ("Calculation check: energy balance", abs(result["energy_error_j"]) < 1, "The calculation lost too much numerical accuracy. Try less extreme starting values, heating rate, or run time.")]
    return checks


def show_rescue_feedback(result: dict, mission: dict) -> None:
    meta = RESCUE_SYSTEMS[mission["name"]]
    checks = rescue_checks(result, mission)
    passed = all(item[1] for item in checks)
    if passed:
        st.success("📡 Aurora crew: " + meta["win"])
    else:
        st.info("📡 Not fixed yet—check the 🔧 items below. Change one setting and try again. Your other repairs are safe.")
    for label, ok, hint in checks:
        st.markdown(f"{'✅' if ok else '🔧'} **{label}**")
        if not ok:
            st.caption(hint)


def campaign_count() -> int:
    wins = st.session_state.get("mission_wins", {})
    return sum(name in wins for name in MISSIONS)


def campaign_xp() -> int:
    count = campaign_count()
    return count * 100 + (200 if count == len(MISSIONS) else 0)


def record_mission_win(result: dict, mission: dict | None) -> bool:
    """One award per distinct mission; only new submitted simulations call this."""
    if mission is None or mission.get("name") not in MISSIONS:
        return False
    name = mission["name"]
    passed, _ = mission_passed(result, mission, {})
    wins = st.session_state.setdefault("mission_wins", {})
    if not passed or name in wins:
        return False
    wins[name] = {
        "initial_pressure_kpa": float(result["initial_pressure_kpa"]),
        "initial_temperature": float(result["initial_temperature"]),
        "initial_volume": float(result["initial_volume"]),
        "heat_rate_w": float(result["heat_rate_w"]),
        "duration_s": float(result["time"][-1]),
        "final_temperature": float(result["temperature"][-1]),
        "final_volume": float(result["volume"][-1]),
        "heat_kj": float(result["heat_j"] / 1000),
    }
    if campaign_count() == len(MISSIONS):
        st.session_state.commander_theme = True
    return True


def apply_campaign_theme() -> None:
    if campaign_count() == len(MISSIONS) and st.session_state.get("commander_theme", False):
        st.markdown('''<style>
.stApp{background:radial-gradient(ellipse at 10% 0%,#61432150,transparent 48%),radial-gradient(ellipse at 95% 20%,#37264845,transparent 45%),#100f19}
.lab-wordmark span,.lab-eyebrow,.lab-page-tag{color:#ffdb8d}
.lab-hero{border-color:#94713b;background:linear-gradient(115deg,#302b23,#1d1d32)}
.lab-hero h1 span{color:#ffdb8d}
[data-testid="stForm"],[data-testid="stExpander"]{border-color:#806437}
[data-testid="stMetric"]{border-top-color:#ffcf78;background:linear-gradient(135deg,#302b23,#191d30)}
[data-testid="stFormSubmitButton"] button[kind="primary"]{background:linear-gradient(100deg,#ffd382,#ffeabb);color:#30200b}
</style>''', unsafe_allow_html=True)


def next_campaign_mission() -> None:
    wins = st.session_state.get("mission_wins", {})
    for name in MISSIONS:
        if name not in wins:
            st.session_state.selected_mission = name
            clear_previous_result()
            return


def commander_award() -> str:
    """A portable, printable record of the first passing run for each mission."""
    wins = st.session_state.get("mission_wins", {})
    if not all(name in wins for name in MISSIONS):
        return ""
    rows = "".join(
        f"<tr><td>{escape(name)}<br><small>{escape(CAMPAIGN[name]['badge'])}</small></td>"
        f"<td>{wins[name]['initial_pressure_kpa']:.1f}</td>"
        f"<td>{wins[name]['initial_temperature']:.2f}</td>"
        f"<td>{wins[name]['initial_volume']:.4f}</td>"
        f"<td>{wins[name]['heat_rate_w']:.1f}</td>"
        f"<td>{wins[name]['duration_s']:.1f}</td>"
        f"<td>{wins[name]['final_temperature']:.2f}</td>"
        f"<td>{wins[name]['final_volume']:.4f}</td>"
        f"<td>{wins[name]['heat_kj']:.2f}</td></tr>"
        for name in MISSIONS
    )
    return '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>ThermoLab · Mission Commander</title><style>
body{margin:0;padding:40px 20px;background:#10131e;color:#e9eef8;font:16px system-ui,sans-serif}main{max-width:1000px;margin:auto;border:2px solid #c59c52;border-radius:24px;padding:40px;background:#191e2c}h1{font-size:clamp(30px,6vw,52px);color:#ffdc92;margin:15px 0}p{line-height:1.7;color:#bdccdd}.eyebrow{letter-spacing:.2em;text-transform:uppercase;color:#ffdc92;font-size:12px}.ribbon{display:inline-block;padding:10px 18px;border:1px solid #c59c52;border-radius:24px;color:#ffdc92;margin:12px 0 24px}table{width:100%;border-collapse:collapse;font-size:13px}th,td{text-align:left;padding:13px 8px;border-bottom:1px solid #394353}th{color:#ffe4ae}small{color:#a4bacd}.scroll{overflow:auto}@media print{body{background:white;color:#152032;padding:0}main{background:white;border-color:#ab8138}h1,.eyebrow,.ribbon,th{color:#775617}p,small{color:#344358}td{border-color:#ccc}} </style><main><div class="eyebrow">ThermoLab / Project Aurora</div><h1>Mission Commander</h1><p>You completed all four thermal trials and earned every campaign badge.</p><div class="ribbon">4 / 4 missions · 600 XP · Aurora Gold unlocked</div><h2>Your successful mission record</h2><p>These are the first passing simulations recorded during your campaign.</p><div class="scroll"><table><thead><tr><th>Mission / Badge</th><th>P₁ (kPa)</th><th>T₁ (K)</th><th>V₁ (m³)</th><th>Heat rate (W)</th><th>Time (s)</th><th>Final T (K)</th><th>Final V (m³)</th><th>Q (kJ)</th></tr></thead><tbody>''' + rows + '''</tbody></table></div><p><small>ThermoLab in-app achievement · Ideal air, fixed mass, constant pressure. Keep this file as your completion record or print it from your browser.</small></p></main></html>'''


def show_campaign() -> None:
    count = campaign_count()
    xp = campaign_xp()
    rank = ["Lab Recruit", "Thermal Cadet", "Systems Analyst", "Thermal Specialist", "Mission Commander"][count]
    wins = st.session_state.get("mission_wins", {})
    st.markdown('''<style>
.campaign-hero{padding:26px 30px;border:1px solid #7760ac;border-radius:22px;background:radial-gradient(ellipse at 90% 10%,#59438370,transparent 65%),linear-gradient(115deg,#182d3d,#211d36);margin:8px 0 16px}
.campaign-kicker{font-size:10px;letter-spacing:.18em;color:#b4a2f3;font-weight:700;text-transform:uppercase}.campaign-hero h2{font-size:30px;margin:10px 0;color:#f0ebff}.campaign-hero p{font-size:14px;line-height:1.7;color:#c1cbe1;margin:0 0 16px}.campaign-meta{display:flex;gap:10px;flex-wrap:wrap}.campaign-meta span{padding:7px 11px;border:1px solid #b8a4ff55;border-radius:20px;background:#111b2d;color:#d7d4ff;font-size:12px}
.campaign-badge{padding:16px 12px;background:#142034;border:1px solid #34445d;border-radius:15px;min-height:145px;margin-bottom:12px}.campaign-badge.earned{background:linear-gradient(140deg,#183c37,#152439);border-color:#7de1bf}.campaign-badge .symbol{font-size:24px}.campaign-badge b{display:block;color:#e3edf9;font-size:13px;margin:8px 0}.campaign-badge small{font-size:11px;color:#adc1d5}.campaign-reward{padding:24px;border:1px solid #aa8849;border-radius:17px;background:linear-gradient(115deg,#342b22,#211f34);margin:16px 0}.campaign-reward h3{color:#ffdc92;margin:0 0 10px}.campaign-reward p{color:#e4d2ae;font-size:14px;line-height:1.7;margin:0}
</style>''', unsafe_allow_html=True)
    st.markdown(f'''<section class="campaign-hero"><div class="campaign-kicker">Project Aurora / Space rescue</div><h2>Your ship is stranded. Bring everyone home.</h2><p>Fix the ship’s <strong>four systems</strong> so the crew can get home. Each mission fixes one system and earns a badge + 100 XP. Fix all four to unlock <strong>Launch Aurora</strong>, the gold theme, and 200 bonus XP.</p><div class="campaign-meta"><span>{escape(rank)}</span><span>{xp} XP</span><span>{count} / {len(MISSIONS)} ship systems restored</span></div></section>''', unsafe_allow_html=True)
    st.markdown("**How to play**\n\n1. Choose a ship system below.\n2. Read its goals and change a setting.\n3. Click **Run ship-system test 🚀** and check the results.\n4. Once it passes, choose the next system. Fix all four, then click **Launch Aurora**.")
    show_rescue_ship()
    st.progress(count / len(MISSIONS), text=f"Ship repairs · {count} of {len(MISSIONS)} systems fixed")
    for col, (name, meta) in zip(st.columns(4), CAMPAIGN.items()):
        earned = name in wins
        state = "earned" if earned else ""
        status = "✓ ONLINE · badge earned" if earned else "OFFLINE · repair for 100 XP"
        with col:
            st.markdown(f'<div class="campaign-badge {state}"><span class="symbol" style="color:{meta["color"]}">{meta["icon"]}</span><b>{escape(RESCUE_SYSTEMS[name]["system"])}</b><small>{escape(name)}<br>{status}</small></div>', unsafe_allow_html=True)
    if count == len(MISSIONS):
        st.markdown('<div class="campaign-reward"><h3>🚀 All systems online. Ready for launch.</h3><p>The crew is strapped in. You have earned 600 XP, every badge, and Aurora Gold. Launch the ship to bring everyone home.</p></div>', unsafe_allow_html=True)
        launch_label = "Replay the rescue launch 🚀" if st.session_state.get("ship_launched", False) else "Launch Aurora — bring the crew home 🚀"
        st.button(launch_label, key="launch_aurora", on_click=launch_rescue, type="primary", use_container_width=True)
        st.download_button("Download Commander mission record", data=commander_award(), file_name="thermolab_commander_award.html", mime="text/html", key="commander_download")
        label = "Use original colors" if st.session_state.get("commander_theme", False) else "Activate Aurora Gold"
        if st.button(label, key="switch_commander_theme"):
            st.session_state.commander_theme = not st.session_state.get("commander_theme", False)
            st.rerun()
        apply_campaign_theme()
    else:
        st.caption(f"{len(MISSIONS)-count} systems left to fix. Play in any order. Each mission awards points once.")
        st.button("Choose the next system to fix →", key="next_campaign_mission", on_click=next_campaign_mission)
    st.caption("The rescue story is pretend; the heat, temperature, and volume results come from the thermodynamics model.")
    st.caption("Your repairs stay saved while this app session is open. Restarting or losing the session may reset them. After all four missions, download your record to keep it.")


MISSION_GUIDE = {
    "Safe Expansion": {
        "goals": ["Make the final volume **0.19 m³ or more**.", "Keep the final temperature **580 K or less**.", "Use a **positive** heating/cooling rate to add heat."],
        "first": "Start by changing **Heating/cooling rate** or **Run time**. More heat makes the gas warmer and larger.",
        "hint": "Volume too small? Try a little more heat or time. Too hot? Try less. Check both limits after every run.",
    },
    "Cooling Contraction": {
        "goals": ["Make the final volume **0.085 m³ or less**.", "Keep the final temperature **250 K or more**.", "Use a **negative** heating/cooling rate to remove heat."],
        "first": "Start with a negative **Heating/cooling rate**. For example, −150 W cools the gas; +150 W heats it.",
        "hint": "Volume still too large? Cool a little more or run longer. Below 250 K? Cool less or shorten the run. A more negative number removes more heat.",
    },
    "High-Pressure Expansion": {
        "goals": ["Set absolute system pressure to **300 kPa or more**.", "Make the final volume **0.14 m³ or more**.", "Keep the final temperature **450 K or less**."],
        "first": "Check **Absolute system pressure** first. Then change the heat-transfer rate or run time to reach the volume target.",
        "hint": "Keep the absolute system pressure at 300 kPa or higher throughout the run. Add enough heat to expand the gas, but reduce it if the final temperature goes above 450 K.",
    },
    "Energy-Smart Expansion": {
        "goals": ["Make the final volume **0.14 m³ or more**.", "Keep the final temperature **450 K or less**.", "Add heat, using **no more than 40 kJ** in total."],
        "first": "Use a positive **Heating/cooling rate**. Change the rate or **Run time**, then check the **Heat transfer** result.",
        "hint": "Total heat = rate × time. For example, 500 W for 60 s adds 30,000 J, or 30 kJ. Stay at or below 40 kJ and check the volume and temperature too.",
    },
}


def show_mission_brief(mission_name: str) -> None:
    meta = CAMPAIGN[mission_name]
    guide = MISSION_GUIDE[mission_name]
    st.markdown(f"### {RESCUE_SYSTEMS[mission_name]['icon']} {RESCUE_SYSTEMS[mission_name]['title']}")
    st.write(RESCUE_SYSTEMS[mission_name]["brief"])
    st.markdown("**To fix this system, meet every goal:**\n\n" + "\n".join("- " + goal for goal in guide["goals"]))
    st.info("**What to change first:** " + guide["first"] + " You can leave the other starting values as they are for your first try.")
    st.markdown("**Next:** Click **Run ship-system test 🚀** below. Scroll to the results: ✅ means a goal is met; 🔧 tells you what still needs changing.")
    attempts = st.session_state.get("mission_attempts", {}).get(mission_name, 0)
    cleared = mission_name in st.session_state.get("mission_wins", {})
    st.caption(f"Reward: {meta['badge']} badge + 100 XP · {'Already earned' if cleared else 'Earn it by passing once'} · Tries: {attempts}")
    with st.expander("Need help? Show a simple hint"):
        st.write(guide["hint"])
        st.caption("Try changing one setting at a time. You lose no points for trying again, and repaired systems stay fixed.")
    with st.expander("Want the physics? Show the engineering explanation"):
        st.write(meta["hint"])


def init_state() -> None:
    st.session_state.setdefault("mission_wins", {})
    st.session_state.setdefault("mission_attempts", {})
    if "page" not in st.session_state:
        st.session_state.page = "Main Menu"
    if "result" not in st.session_state:
        st.session_state.result = None


def clear_previous_result() -> None:
    st.session_state.result = None


def apply_theme() -> None:
    """Self-contained styling: no fonts, images, or stylesheets to download."""
    st.markdown(r'''<style>
:root{--lab-bg:#090f1b;--lab-panel:#121e30;--lab-line:#2a3a53;--lab-text:#eef4ff;--lab-muted:#acbad1;--lab-teal:#74ead5;--lab-blue:#9dafff;--lab-amber:#ffbf79;color-scheme:dark}
.stApp{background:radial-gradient(ellipse at 8% 0%,#17333b70,transparent 40%),radial-gradient(ellipse at 95% 18%,#322a5f50,transparent 42%),var(--lab-bg);color:var(--lab-text)}
[data-testid="stHeader"]{background:#090f1be8;border-bottom:1px solid #ffffff08}
.block-container{max-width:1260px;padding-top:2.8rem;padding-bottom:3rem}
h1,h2,h3,h4{color:var(--lab-text);letter-spacing:-.025em}
p,label,li{color:inherit}
[data-testid="stCaptionContainer"]{color:var(--lab-muted)}
[data-testid="stWidgetLabel"] p{color:#d8e3f5}
[data-testid="stForm"],[data-testid="stExpander"]{background:#121e30b8;border:1px solid var(--lab-line);border-radius:18px}
[data-testid="stForm"]{padding:1.5rem}
[data-testid="stMetric"]{background:linear-gradient(135deg,#172b3b,#131c2f);border:1px solid #35505f;border-top:3px solid #74ead5;border-radius:15px;padding:18px 20px;min-height:125px}
[data-testid="stMetricLabel"]{color:var(--lab-muted)}
[data-testid="stMetricValue"]{color:#e8fff9;font-weight:650}
[data-testid="stNumberInput"] input,[data-testid="stTextInput"] input{background:#0c1524;color:#f0f6ff;caret-color:var(--lab-teal)}
[data-testid="stNumberInput"] [data-baseweb="input"], [data-testid="stSelectbox"] [data-baseweb="select"]>div{background:#0c1524;color:#f0f6ff;border-color:#3b506c;border-radius:10px}
[data-testid="stNumberInput"] button{background:#21324a;color:#e0ebff}
[role="listbox"]{background:#17253a;color:#edf5ff}
[data-testid="stAlert"]{border-radius:12px}
.stButton button,[data-testid="stFormSubmitButton"] button{border-radius:11px;border:1px solid #4b657b;background:#17283d;color:#e8f1ff;min-height:45px;font-weight:600;transition:background .18s,border-color .18s,transform .18s}
.stButton button:hover{background:#254059;border-color:#78c7c1;color:#fff;transform:translateY(-1px)}
.stButton button:focus-visible,[data-testid="stFormSubmitButton"] button:focus-visible{outline:3px solid #74ead5;outline-offset:3px}
[data-testid="stFormSubmitButton"] button[kind="primary"]{background:linear-gradient(100deg,#66ddc8,#9ab9ff);color:#071d27;border:0}
[data-testid="stFormSubmitButton"] button[kind="primary"]:hover{background:#a1f6e4;color:#071d27}
.lab-brand{display:flex;justify-content:space-between;align-items:center;gap:16px;margin:0 0 25px;color:#d9e7f7}
.lab-wordmark{font-weight:750;letter-spacing:-.04em;font-size:24px}.lab-wordmark span{color:#74ead5}
.lab-brand small{color:#a0b4cb;font-size:11px;letter-spacing:.13em;text-transform:uppercase}
.lab-hero{position:relative;isolation:isolate;overflow:hidden;display:grid;grid-template-columns:1.35fr 1fr;align-items:center;gap:30px;padding:42px 44px;border:1px solid #385667;border-radius:25px;background:radial-gradient(ellipse at 95% 15%,#5f4b9340,transparent 70%),linear-gradient(115deg,#142c34,#131d35);margin-bottom:30px}
.lab-hero:after{content:"";position:absolute;inset:0;z-index:-1;background-image:linear-gradient(#c5efff05 1px,transparent 1px),linear-gradient(90deg,#c5efff05 1px,transparent 1px);background-size:32px 32px}
.lab-eyebrow{color:#83eedc;font-size:11px;letter-spacing:.16em;font-weight:700;text-transform:uppercase;margin-bottom:20px}
.lab-hero h1{font-size:clamp(32px,4.3vw,58px);line-height:1.08;margin:0 0 20px;padding:0;letter-spacing:-.055em;font-weight:750;color:#f1f7ff}
.lab-hero h1 span{color:#7cebd8}.lab-hero p{color:#b9cbdc;font-size:16px;line-height:1.75;max-width:470px;margin:0 0 23px}
.lab-chips{display:flex;gap:8px;flex-wrap:wrap}.lab-chips span{border:1px solid #6c9da844;background:#0d192a6b;color:#cde2ed;font-size:11px;border-radius:20px;padding:7px 12px}
.lab-apparatus{position:relative;min-height:265px;display:flex;align-items:center;justify-content:center}
.lab-apparatus img{width:100%;max-width:360px;height:auto;filter:drop-shadow(0 18px 26px #0005)}
.lab-section-label{color:#98b1c9;font-size:11px;font-weight:700;letter-spacing:.15em;text-transform:uppercase;margin:3px 0 8px}
.lab-section-heading{font-size:25px;font-weight:650;letter-spacing:-.025em;margin:0 0 18px;color:#eef5ff}
.st-key-mode_free,.st-key-mode_mission,.st-key-mode_real{border-radius:20px!important;padding:24px!important;border:1px solid #32425c!important;min-height:300px;background:#121e30!important}
.st-key-mode_free{background:linear-gradient(155deg,#193a3b,#121e30 75%)!important;border-top:3px solid #74ead5!important}
.st-key-mode_mission{background:linear-gradient(155deg,#2d2d50,#121e30 75%)!important;border-top:3px solid #aaa4ff!important}
.st-key-mode_real{background:linear-gradient(155deg,#3c2e2c,#121e30 75%)!important;border-top:3px solid #ffbf79!important}
.mode-icon{display:inline-flex;align-items:center;justify-content:center;width:44px;height:44px;border-radius:13px;background:#ffffff0b;border:1px solid #ffffff17;font-size:24px;margin-bottom:18px}
.mode-kicker{color:#92a8c1;font-size:10px;font-weight:650;letter-spacing:.15em;text-transform:uppercase;margin-bottom:8px}
.mode-name{font-size:22px;color:#f1f6ff;font-weight:650;letter-spacing:-.02em;margin:0 0 10px}
.mode-copy{color:#bacadd;font-size:14px;line-height:1.7;min-height:70px;margin:0 0 12px}
.st-key-mode_free button{background:#74ead5;color:#082321;border-color:#74ead5}
.st-key-mode_mission button{background:#aaa4ff;color:#1b1740;border-color:#aaa4ff}
.st-key-mode_real button{background:#ffbf79;color:#352211;border-color:#ffbf79}
.st-key-mode_free button p,.st-key-mode_mission button p,.st-key-mode_real button p{color:inherit}
.st-key-mode_free button:hover,.st-key-mode_mission button:hover,.st-key-mode_real button:hover{background:#e6f5ff;color:#091c2b;border-color:#fff}
.lab-how{margin:28px 0 20px;padding:22px 26px;border:1px solid #2b3e54;border-radius:17px;background:#101c2bc9;display:grid;grid-template-columns:repeat(3,1fr);gap:24px}
.lab-step{display:flex;gap:12px;align-items:flex-start}.lab-step b{font-size:11px;color:#7cebd8;background:#73ead512;border:1px solid #73ead52b;padding:6px 8px;border-radius:8px}.lab-step strong{display:block;color:#dce9f8;font-size:13px;margin-bottom:5px}.lab-step p{color:#a8bcd1;font-size:12px;margin:0;line-height:1.6}
.lab-footer{display:flex;justify-content:space-between;flex-wrap:wrap;gap:10px;color:#7892ac;font-size:11px;margin-top:24px;padding-top:18px;border-top:1px solid #283a50}
.lab-page-tag{display:inline-block;border:1px solid #74ead544;color:#9ff2e3;background:#74ead510;font-size:10px;letter-spacing:.13em;padding:6px 11px;border-radius:20px;margin:8px 0 12px;text-transform:uppercase}
.lab-page-copy{color:#aabed5;margin-top:-6px;margin-bottom:24px;max-width:750px;line-height:1.7}
@media(max-width:750px){.block-container{padding-top:1.8rem;padding-left:1rem;padding-right:1rem}.lab-hero{grid-template-columns:1fr;padding:28px 24px;gap:10px}.lab-hero p{font-size:14px}.lab-apparatus{min-height:180px}.lab-apparatus img{max-width:250px}.lab-how{grid-template-columns:1fr;gap:18px}.lab-brand small{font-size:9px}.mode-copy{min-height:0}.st-key-mode_free,.st-key-mode_mission,.st-key-mode_real{min-height:0}.lab-hero h1{font-size:39px}}
@media(prefers-reduced-motion:reduce){.stButton button{transition:none}.stButton button:hover{transform:none}}
</style>''', unsafe_allow_html=True)


def show_brand() -> None:
    st.markdown('<div class="lab-brand"><div class="lab-wordmark">thermo<span>lab.</span></div><small>Thermodynamics Virtual Lab</small></div>', unsafe_allow_html=True)


def hero_illustration() -> str:
    """An illustrative cutaway, embedded so the app remains one downloadable file."""
    svg = '''<svg xmlns="http://www.w3.org/2000/svg" width="380" height="310" viewBox="0 0 380 310">
<defs><linearGradient id="m"><stop stop-color="#3b526b"/><stop offset=".4" stop-color="#c5dae5"/><stop offset=".6" stop-color="#6e8caa"/><stop offset="1" stop-color="#294159"/></linearGradient><linearGradient id="g" x2="0" y2="1"><stop stop-color="#427a8750"/><stop offset="1" stop-color="#70e9ceaa"/></linearGradient><marker id="heatArrow" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0 0L7 3.5L0 7Z" fill="#ffbf79"/></marker></defs>
<circle cx="196" cy="147" r="128" fill="none" stroke="#8bdad218" stroke-dasharray="3 9"/>
<path d="M34 262H351M65 277H321" stroke="#84c9dc35"/>
<rect x="158" y="22" width="33" height="115" rx="4" fill="url(#m)"/>
<rect x="146" y="18" width="57" height="14" rx="4" fill="url(#m)"/>
<rect x="98" y="76" width="154" height="177" rx="12" fill="#0d2035" stroke="#5a829e" stroke-width="2"/>
<rect x="111" y="129" width="128" height="109" fill="url(#g)"/>
<rect x="98" y="76" width="12" height="168" fill="url(#m)"/><rect x="240" y="76" width="12" height="168" fill="url(#m)"/>
<rect x="107" y="113" width="135" height="23" rx="4" fill="url(#m)"/>
<path d="M111 120H238M111 129H238" stroke="#283f57" stroke-width="2"/>
<rect x="89" y="240" width="172" height="15" rx="4" fill="url(#m)"/>
<g fill="#c3fff0"><circle cx="130" cy="154" r="3"/><circle cx="173" cy="171" r="3"/><circle cx="214" cy="155" r="3"/><circle cx="148" cy="198" r="3"/><circle cx="196" cy="210" r="3"/><circle cx="224" cy="225" r="3"/><circle cx="121" cy="226" r="3"/><circle cx="206" cy="186" r="3"/></g>
<path d="M62 158H95M62 184H95M62 210H95M288 158H255M288 184H255M288 210H255" fill="none" stroke="#ffbf79" stroke-width="2" stroke-linecap="round" marker-end="url(#heatArrow)"/>
<path d="M259 125H284M259 210H284" stroke="#79cbb7"/><text x="290" y="129" fill="#d4eee8" font-size="12" font-family="sans-serif">V ↑</text><text x="290" y="214" fill="#a1c6d8" font-size="11" font-family="sans-serif">P = const.</text>
<text x="174" y="306" text-anchor="middle" fill="#ffca90" font-size="10" font-family="sans-serif" letter-spacing="2">HEAT IN → EXPANSION</text></svg>'''
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def show_main_menu() -> None:
    illustration = hero_illustration()
    st.markdown(f'''<section class="lab-hero"><div><div class="lab-eyebrow">Explore energy in motion</div><h1>Add heat.<br><span>Watch it move.</span></h1><p>Turn thermodynamics into something you can see. Experiment with air, move a piston, and discover where the energy goes.</p><div class="lab-chips"><span>Interactive simulations</span><span>Run comparisons</span><span>Engineering applications</span></div></div><div class="lab-apparatus"><img src="{illustration}" alt="Illustrative piston cutaway showing heat input and gas expansion at constant pressure"></div></section>''', unsafe_allow_html=True)
    st.markdown('<div class="lab-section-label">Your experiment starts here</div><div class="lab-section-heading">Choose your path</div>', unsafe_allow_html=True)
    options = [
        ("Free Play", "free", "↗", "01 / Experiment", "Your settings. Your discovery.", "Change pressure, temperature, volume, and heat input. Compare your latest run with the one before it.", "Start experimenting →"),
        ("Mission Modes", "mission", "◎", "02 / Challenge", "A goal worth solving.", "Aurora is stranded. Restore four ship systems, unlock the jump drive, and bring the crew home.", "Choose a mission →"),
        ("Real Applications", "real", "⚙", "03 / Connect", "From the lab to the world.", "Explore a robot gripper, an engine piston, and a compressor—with explanations of the physics behind them.", "Explore applications →"),
    ]
    for column, (name, key, icon, kicker, tagline, description, button) in zip(st.columns(3), options):
        with column:
            with st.container(border=True, key=f"mode_{key}"):
                st.markdown(f'<div class="mode-icon">{icon}</div><div class="mode-kicker">{kicker}</div><div class="mode-name">{name}</div><div class="mode-copy"><strong>{tagline}</strong><br>{description}</div>', unsafe_allow_html=True)
                if st.button(button, key=f"menu_{name}", use_container_width=True):
                    st.session_state.page = name
                    st.session_state.result = None
                    st.rerun()
    st.markdown('''<div class="lab-how"><div class="lab-step"><b>01</b><div><strong>Set the conditions</strong><p>Choose how your experiment begins.</p></div></div><div class="lab-step"><b>02</b><div><strong>Run &amp; watch</strong><p>Follow the piston, temperature, and volume.</p></div></div><div class="lab-step"><b>03</b><div><strong>Change &amp; compare</strong><p>Try a new setting and see what changes.</p></div></div></div>''', unsafe_allow_html=True)
    with st.expander("Inside the model · assumptions & equations"):
        st.markdown("Air is modeled as a **closed system** with fixed mass. A frictionless piston moves slowly enough to stay in mechanical equilibrium. A constant total downward load (including piston weight) keeps the **absolute system pressure** fixed, so this is a **constant-pressure (isobaric)** process. Air is ideal, specific heats are constant, and the gas is assumed to have one uniform bulk temperature. Heat enters or leaves at a constant rate; leakage, mass flow, friction, and spatial temperature gradients are not modeled. The piston area is illustrative (0.10 m²).")
        st.latex(r"m=\frac{P_1V_1}{RT_1} \qquad T(t)=T_1+\frac{\dot Q\,t}{m c_p} \qquad V(t)=\frac{mRT(t)}{P}")
        st.latex(r"Q=\dot Q\,\Delta t=m c_p\Delta T \qquad W_{by}=P(V_2-V_1) \qquad \Delta U=m c_v\Delta T \qquad Q=\Delta U+W_{by}")
        st.caption("Sign convention: Q̇ is positive into the gas and negative out of the gas. The pressure input is absolute pressure.")
        st.latex(r"\Delta x=\frac{V_2-V_1}{A} \qquad P_{gas,abs}=P_{atm}+\frac{F_{load,total}}{A}")
        st.caption("Heat arrows show energy crossing the cylinder wall at the selected constant heat-transfer rate. The uniform-temperature assumption represents ideal mixing; the app does not calculate temperature gradients or heat spreading. Particle paths illustrate random 2D motion with a Maxwell-like spread of speeds, not a full molecular-dynamics simulation.")
    st.markdown('<div class="lab-footer"><span>Built to make thermodynamics visible.</span><span>Ideal air · Closed system · Constant pressure</span></div>', unsafe_allow_html=True)


def input_form(prefix: str, defaults: dict[str, float], mission: dict | None = None) -> dict | None:
    with st.form(f"inputs_{prefix}"):
        st.markdown("### Change your settings here" if mission else "### Starting conditions and run settings")
        col1, col2, col3 = st.columns(3)
        with col1:
            pressure = st.number_input(
                "Absolute system pressure (kPa; constant during run)", min_value=1.0, value=float(defaults["pressure"]), step=10.0, key=f"{prefix}_p"
            )
            volume = st.number_input(
                "Initial volume (m³)", min_value=0.0001, value=float(defaults["volume"]), format="%.4f", key=f"{prefix}_v"
            )
        with col2:
            temperature = st.number_input(
                "Initial temperature (K)", min_value=1.0, value=float(defaults["temperature"]), step=10.0, key=f"{prefix}_t"
            )
            heat_rate = st.number_input(
                "Heat-transfer rate, Q̇ (W; negative means heat leaves gas)", value=float(defaults["rate"]), step=50.0, key=f"{prefix}_qdot"
            )
        with col3:
            duration = st.number_input(
                "Run time (s)", min_value=0.1, value=float(defaults["duration"]), step=5.0, key=f"{prefix}_duration"
            )
            if mission is None and prefix == "free_play":
                target_volume = st.number_input(
                    "Target volume (m³)", min_value=0.0001, value=0.14, format="%.4f", key="free_target_v"
                )
                max_temperature = st.number_input(
                    "Maximum temperature (K)", min_value=1.0, value=450.0, step=10.0, key="free_max_t"
                )
            else:
                target_volume = mission.get("target_volume") if mission else None
                max_temperature = mission.get("max_temperature") if mission else None

        if mission:
            st.info(f"Remember: {mission['description']} You can change the settings; the goals stay the same.")
        elif prefix == "free_play":
            st.caption("Free Play targets are optional checks. Change them to set your own goal.")

        submitted = st.form_submit_button("Run ship-system test 🚀" if mission else "Run simulation", type="primary", use_container_width=True)

    if not submitted:
        return None

    return {
        "pressure_kpa": pressure,
        "volume_m3": volume,
        "temperature_k": temperature,
        "heat_rate_w": heat_rate,
        "duration_s": duration,
        "target_volume": target_volume,
        "max_temperature": max_temperature,
    }


def calculate(data: dict) -> dict:
    """Model fixed-mass ideal air in a quasi-static, constant-pressure process.

    Positive heat rate means heat into the gas. With only boundary work and
    negligible kinetic/potential-energy changes, Q = ΔU + W_by = m cp ΔT.
    """
    p_pa = data["pressure_kpa"] * 1000.0
    v1 = data["volume_m3"]
    t1 = data["temperature_k"]
    qdot = data["heat_rate_w"]
    duration = data["duration_s"]

    if p_pa <= 0 or v1 <= 0 or t1 <= 0 or duration <= 0:
        raise ValueError("Pressure, initial volume, initial temperature, and run time must be greater than zero.")

    mass = p_pa * v1 / (R_AIR * t1)
    time = np.linspace(0.0, duration, 101)
    temperature = t1 + qdot * time / (mass * CP_AIR)
    if np.any(temperature <= 0):
        raise ValueError("Cooling would bring the gas to 0 K or below. Use a smaller cooling rate or shorter run time.")

    # Pressure and mass are fixed, so ideal-gas volume follows temperature.
    volume = mass * R_AIR * temperature / p_pa
    pressure = np.full_like(time, data["pressure_kpa"])
    heat_j_series = qdot * time
    work_j_series = p_pa * (volume - v1)
    delta_u_j_series = mass * CV_AIR * (temperature - t1)
    energy_error_j_series = heat_j_series - work_j_series - delta_u_j_series

    return {
        "mass": mass,
        "time": time,
        "temperature": temperature,
        "volume": volume,
        "pressure_kpa": pressure,
        "heat_j": float(heat_j_series[-1]),
        "work_j": float(work_j_series[-1]),
        "delta_u_j": float(delta_u_j_series[-1]),
        "energy_error_j": float(energy_error_j_series[-1]),
        "heat_j_series": heat_j_series,
        "work_j_series": work_j_series,
        "delta_u_j_series": delta_u_j_series,
        "energy_error_j_series": energy_error_j_series,
        "initial_volume": v1,
        "initial_temperature": t1,
        "initial_pressure_kpa": data["pressure_kpa"],
        "heat_rate_w": qdot,
    }


def mission_passed(result: dict, mission: dict | None, free_targets: dict) -> tuple[bool, str]:
    vf = result["volume"][-1]
    tf = result["temperature"][-1]
    q = result["heat_j"]
    p = result["initial_pressure_kpa"]
    qdot = result["heat_rate_w"]

    if mission is None:
        ok = vf >= free_targets["target_volume"] and tf <= free_targets["max_temperature"]
        return ok, "Your Free Play targets are met." if ok else "Adjust your settings and run again to meet both Free Play targets."

    name = mission["name"]
    if name == "Safe Expansion":
        ok = vf >= 0.19 and tf <= 580.0 and qdot > 0
    elif name == "Cooling Contraction":
        ok = vf <= 0.085 and tf >= 250.0 and qdot < 0
    elif name == "High-Pressure Expansion":
        ok = p >= 300.0 and vf >= 0.14 and tf <= 450.0
    else:
        ok = vf >= 0.14 and tf <= 450.0 and 0.0 < q <= 40000.0 and abs(result["energy_error_j"]) < 1.0
    return ok, "System fixed!" if ok else "Not fixed yet. Check the goals below, change one setting, and try again."


def remember_run(page: str, result: dict) -> None:
    """Advance comparison only after a valid new simulation, within this mode."""
    history = st.session_state.setdefault("run_history", {})
    old = history.get(page, {})
    result["run_number"] = old.get("count", 0) + 1
    history[page] = {
        "count": result["run_number"],
        "previous": old.get("current"),
        "current": result,
    }


def show_charts(result: dict, previous: dict | None = None) -> None:
    st.markdown("### Compare simulation runs")
    current_label = f"Run {result.get('run_number', 1)} · Current"
    previous_label = f"Run {previous.get('run_number', 1)} · Previous" if previous is not None else None
    if previous is None:
        st.caption("Run the simulation again with different settings to compare your last two runs. Comparisons are saved separately for each mode, mission, and application during this session.")
    else:
        st.caption("Solid teal: current run. Dashed amber: previous run. Each curve uses its own run time; matching curves overlap.")

    background, panel = "#0c1420", "#111e2c"
    current_color, previous_color = "#73dfcc", "#ffba7c"
    # Local styling keeps Matplotlib defaults elsewhere untouched.
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10}):
        fig, axes = plt.subplots(2, 2, figsize=(12, 7.8), constrained_layout=True)
        fig.set_facecolor(background)
        charts = [
            ("Absolute pressure vs. time", "time", "pressure_kpa", "Time (s)", "Absolute pressure (kPa)"),
            ("Temperature vs. time", "time", "temperature", "Time (s)", "Temperature (K)"),
            ("Volume vs. time", "time", "volume", "Time (s)", "Volume (m³)"),
            ("Pressure–volume diagram", "volume", "pressure_kpa", "Volume (m³)", "Absolute pressure (kPa)"),
        ]
        for ax, (title, xkey, ykey, xlabel, ylabel) in zip(axes.flat, charts):
            ax.set_facecolor(panel)
            ax.plot(result[xkey], result[ykey], color=current_color, linewidth=2.6,
                    label=current_label, zorder=3)
            if previous is not None:
                # Dashed line remains visible even when both runs coincide.
                ax.plot(previous[xkey], previous[ykey], color=previous_color,
                        linewidth=2.1, linestyle=(0, (5, 4)), label=previous_label, zorder=4)
                ax.plot(previous[xkey][-1], previous[ykey][-1], marker="o", markersize=8,
                        markerfacecolor=panel, markeredgecolor=previous_color,
                        markeredgewidth=1.5, zorder=5)
            ax.plot(result[xkey][-1], result[ykey][-1], marker="o", markersize=4,
                    color=current_color, zorder=6)
            ax.set_title(title, loc="left", fontsize=13, color="#edf5fc", pad=15)
            ax.set_xlabel(xlabel, color="#bdcedc", labelpad=9)
            ax.set_ylabel(ylabel, color="#bdcedc", labelpad=9)
            ax.tick_params(colors="#a4bacb", labelsize=9)
            ax.ticklabel_format(style="plain", axis="both", useOffset=False)
            for spine in ax.spines.values():
                spine.set_color("#304557")
            ax.grid(True, color="#304557", linewidth=0.7, alpha=0.5)
            ax.set_axisbelow(True)
            ax.margins(x=0.045, y=0.18)
            legend = ax.legend(loc="best", facecolor=panel, edgecolor="#304557", fontsize=9)
            for label in legend.get_texts():
                label.set_color("#dce9f3")
        try:
            st.pyplot(fig, use_container_width=True)
        finally:
            plt.close(fig)

    rows = []
    for run, label in ([(previous, previous_label)] if previous is not None else []) + [(result, current_label)]:
        rows.append({
            "Run": label,
            "P₁ (kPa)": f"{run['initial_pressure_kpa']:.1f}",
            "T₁ (K)": f"{run['initial_temperature']:.2f}",
            "V₁ (m³)": f"{run['initial_volume']:.4f}",
            "Heat rate (W)": f"{run['heat_rate_w']:.1f}",
            "Time (s)": f"{run['time'][-1]:.1f}",
            "Final T (K)": f"{run['temperature'][-1]:.2f}",
            "Final V (m³)": f"{run['volume'][-1]:.4f}",
            "Q (kJ)": f"{run['heat_j'] / 1000:.2f}",
        })
    st.dataframe(pd.DataFrame(rows).set_index("Run"), use_container_width=True)


def show_piston_animation(result: dict) -> None:
    """Render an interactive cutaway with positions interpolated from model data."""
    st.markdown("### Application in motion" if result.get("application_scene") else "### Piston-cylinder in motion")
    st.caption("Constant-pressure (isobaric) process · fixed gas mass · frictionless, slow-moving piston under a constant total load. Absolute pressure stays fixed. Piston displacement follows Δx = ΔV/A; the drawing scale is adjusted to fit. Heat arrows show boundary heat transfer; the uniform gas temperature and particle paths are illustrative assumptions.")
    payload = {
        key: np.asarray(result[key], dtype=float).tolist()
        for key in ("time", "temperature", "volume", "pressure_kpa")
    }
    payload["rate"] = float(result["heat_rate_w"])
    payload["heat_j"] = np.asarray(result["heat_j_series"], dtype=float).tolist()
    payload["work_j"] = np.asarray(result["work_j_series"], dtype=float).tolist()
    payload["area"] = PISTON_AREA
    payload["application"] = result.get("application_scene")
    html = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<style>
*{box-sizing:border-box}body{margin:0;background:#0c1420;color:#e5edf5;font:14px system-ui,sans-serif}
.lab{max-width:1000px;margin:0 auto;border:1px solid #2b3b4d;border-radius:18px;overflow:hidden;background:radial-gradient(ellipse at 30% 40%,#1c3042,#0c1420 70%)}
header{padding:18px 22px;display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #263544}
h1{font-size:16px;margin:0;font-weight:600}small{color:#99aec1}.badge{font-size:11px;letter-spacing:1.6px;color:#72decd}
canvas{width:100%;height:auto;display:block;aspect-ratio:1000/540}
.controls{padding:14px 20px 18px;border-top:1px solid #263544;background:#111d2b;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
button,select{background:#24384b;border:1px solid #425b70;color:#eef6ff;padding:9px 13px;border-radius:8px;font:inherit;cursor:pointer}
button:hover{background:#36536d}button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid #7ce8d6;outline-offset:3px}
#toggle{min-width:85px}#seek{flex:1;min-width:100px;accent-color:#70ddce}#clock{font-variant-numeric:tabular-nums;color:#bcd0df;min-width:96px}
.note{margin:0;padding:0 20px 16px;color:#98adbf;font-size:12px;line-height:1.5;background:#111d2b}
@media(max-width:550px){header{padding:14px}.badge{font-size:9px}.controls{padding:12px;gap:8px}button,select{padding:8px}.note{padding:0 12px 12px}}
</style></head><body><main class="lab">
<header><div><h1>Thermal expansion lab</h1><small>Air / moving boundary</small></div><span class="badge" id="state">HEATING</span></header>
<canvas id="scene" width="1600" height="864" role="img" aria-label="Animated cutaway of a piston-cylinder, with temperature, pressure, volume and energy readouts"></canvas>
<div class="controls"><button id="toggle" type="button">Pause</button><button id="replay" type="button">Replay</button><input id="seek" type="range" min="0" max="1000" value="0" aria-label="Simulation timeline"><span id="clock"></span><select id="speed" aria-label="Playback speed"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select></div>
<p class="note">Drag the timeline to inspect the run. Arrows show heat crossing the cylinder wall, not gas flow; the model assumes a constant heat-transfer rate and a uniform gas temperature. Dots show illustrative 2D molecular motion with random directions, wall reflections, and speeds that scale approximately with √T; they are not a molecular-dynamics calculation. Piston travel follows ΔV/A; the drawing is scaled to fit. Playback time is compressed.</p>
</main><script>
'use strict';
const d=__SIMULATION_DATA__;
const canvas=document.getElementById('scene'),ctx=canvas.getContext('2d');
const seek=document.getElementById('seek'),toggle=document.getElementById('toggle'),clock=document.getElementById('clock');
const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches;
let playing=!reduced, progress=0, last=null;
const duration=d.time[d.time.length-1], maxV=Math.max(...d.volume)*1.22;
const floor=429, chamberHeight=303, left=211, right=481;
// Fit the drawing to the run, but anchor piston motion to Δx = ΔV / A.
const pixelsPerMeter=chamberHeight*d.area/maxV;
const initialGasHeight=d.volume[0]/d.area*pixelsPerMeter;
const heating=d.rate>0,cooling=d.rate<0;
const accent=heating?'#ffac69':cooling?'#72cbff':'#9ddbcf';
document.getElementById('state').textContent=heating?'HEATING / EXPANDING':cooling?'COOLING / CONTRACTING':'THERMAL EQUILIBRIUM';
document.getElementById('state').style.color=accent;
if(d.application){document.querySelector('h1').textContent={robot:'Robotic gripper work cell',engine:'Engine power-stroke analogy',compressor:'Compressor thermal-contraction analogy'}[d.application]}
function sample(a,f){const x=f*(a.length-1),i=Math.floor(x);return a[i]+(a[Math.min(i+1,a.length-1)]-a[i])*(x-i)}
function visualStroke(v,pixels){const physical=(v-d.volume[0])/d.area,full=(maxV-d.volume[0])/d.area;return full===0?0:physical/full*pixels}
function box(x,y,w,h,fill,r=0){ctx.fillStyle=fill;ctx.beginPath();ctx.roundRect(x,y,w,h,r);ctx.fill()}
function line(x,y,x2,y2,c,w=1){ctx.strokeStyle=c;ctx.lineWidth=w;ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x2,y2);ctx.stroke()}
function text(s,x,y,size=13,color='#b7c9d8',align='left'){ctx.font=`${size}px system-ui,sans-serif`;ctx.fillStyle=color;ctx.textAlign=align;ctx.fillText(s,x,y)}
function metal(x,w){const g=ctx.createLinearGradient(x,0,x+w,0);g.addColorStop(0,'#344858');g.addColorStop(.24,'#a6b7c4');g.addColorStop(.45,'#e3edf2');g.addColorStop(.6,'#7e94a5');g.addColorStop(1,'#283c4b');return g}
function arrow(x,y,x2,y2,color){line(x,y,x2,y2,color,2);const a=Math.atan2(y2-y,x2-x);line(x2,y2,x2-8*Math.cos(a-.5),y2-8*Math.sin(a-.5),color,2);line(x2,y2,x2-8*Math.cos(a+.5),y2-8*Math.sin(a+.5),color,2)}
function value(label,v,unit,x,y){text(label.toUpperCase(),x,y,11,'#88a0b6');text(v,x,y+34,29,'#eff7ff');text(unit,x,y+54,12,'#8eaac0')}
function reflect(t){const f=((t%2)+2)%2;return f<=1?f:2-f}
function random01(i,j){const x=Math.sin((i+1)*127.1+(j+1)*311.7)*43758.5453123;return x-Math.floor(x)}
function normal01(i,j){const u1=Math.max(1e-9,random01(i,j*2)),u2=random01(i,j*2+1);return Math.sqrt(-2*Math.log(u1))*Math.cos(2*Math.PI*u2)}
function particlePosition(i,f){
 const totalSteps=f*48,wholeSteps=Math.floor(totalSteps),partial=totalSteps-wholeSteps;
 let u=.04+.92*random01(i,90),v=.04+.92*random01(i,91);
 // Persistent Maxwell-like velocity components produce straight flight between elastic wall reflections.
 const vx=.075*normal01(i,0),vy=.075*normal01(i,1),t0=Math.max(1,d.temperature[0]);
 for(let step=0;step<wholeSteps;step++){
  const temp=sample(d.temperature,(step+.5)/48),scale=Math.sqrt(Math.max(1,temp)/t0);
  u=reflect(u+vx*scale);v=reflect(v+vy*scale);
 }
 if(partial>0){
  const temp=sample(d.temperature,(wholeSteps+partial/2)/48),scale=Math.sqrt(Math.max(1,temp)/t0);
  u=reflect(u+vx*scale*partial);v=reflect(v+vy*scale*partial);
 }
 return [u,v];
}
function disk(x,y,r,fill,stroke=null){ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fillStyle=fill;ctx.fill();if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=2;ctx.stroke()}}
function pipe(points,color='#647f93',width=9){ctx.beginPath();ctx.moveTo(...points[0]);for(const p of points.slice(1))ctx.lineTo(...p);ctx.strokeStyle=color;ctx.lineWidth=width;ctx.lineJoin='round';ctx.stroke();ctx.lineJoin='miter'}
function gasCloud(x,y,w,h,color,f,T){
 if(h<=0||w<=0)return;
 ctx.save();ctx.beginPath();ctx.rect(x,y,w,h);ctx.clip();
 const g=ctx.createLinearGradient(x,y,x+w,y+h);g.addColorStop(0,'#122c3c');g.addColorStop(1,color);
 ctx.globalAlpha=.6;box(x,y,w,h,g);ctx.globalAlpha=1;
 const pathWidth=Math.max(0,w-6), pathHeight=Math.max(0,h-4);
 for(let i=0;i<32;i++){
  const [px,py]=particlePosition(i,f);
  disk(x+3+px*pathWidth,y+2+py*pathHeight,1.7,i%5?'#e4f5ff99':color);
 }
 ctx.restore();
}
function drawHeatFlow(leftWall,rightWall,top,height,f){
 if(!heating&&!cooling)return;
 const fractions=[.24,.5,.76];
 fractions.forEach((fraction,i)=>{
  const phase=(f*6+i/3)%1,y=top+Math.max(8,height)*fraction;
  const shift=phase*14;
  const leftOuter=leftWall-46+shift,leftInner=leftWall+22+shift;
  const rightOuter=rightWall+46-shift,rightInner=rightWall-22-shift;
  const alpha=.35+.55*Math.sin(Math.PI*phase);
  ctx.globalAlpha=alpha;
  if(heating){arrow(leftOuter,y,leftInner,y,accent);arrow(rightOuter,y,rightInner,y,accent)}
  else{arrow(leftInner,y,leftOuter,y,accent);arrow(rightInner,y,rightOuter,y,accent)}
  ctx.globalAlpha=1;
 });
}
function callout(label,x,y,x2,y2){text(label,x,y,11,'#b2c9d9');line(x,y+5,x2,y2,'#6a899e',1)}
function workshop(){
 for(let x=80;x<580;x+=40)line(x,105,x,466,'#233649',.5);
 for(let y=106;y<466;y+=40)line(80,y,580,y,'#233649',.5);
 box(65,462,520,16,metal(65,520),4);box(90,478,20,40,'#324b5e');box(540,478,20,40,'#324b5e');
}
function robotScene(V,T,color,f){
 workshop();
 // Industrial arm, fixed at the work cell; the pneumatic gripper is enlarged below.
 box(93,398,92,61,'#364a5a',8);pipe([[140,400],[151,293],[231,223]],'#c66f27',38);pipe([[140,400],[151,293],[231,223]],'#f4ab48',23);
 disk(140,400,25,metal(115,50),'#182d3d');disk(151,293,22,'#b9cbd7','#233c50');disk(231,223,19,'#879fae','#233c50');
 box(225,210,78,28,metal(225,78),5);
 // Actuator cutaway: its gas length is proportional to model volume.
 const startTravel=d.volume[0]/maxV*116,travel=visualStroke(V,116),pistonX=305+startTravel+travel;
 box(286,197,174,68,metal(286,174),8);box(303,211,140,39,'#0d1b28');
 gasCloud(305,213,Math.max(1,travel),35,color,f,T);
 box(pistonX,208,11,45,metal(pistonX,11),2);box(pistonX+11,222,465-pistonX,15,metal(pistonX+11,465-pistonX),2);
 drawHeatFlow(305,pistonX,213,35,f);
 for(const x of [290,451]){disk(x+3,204,3,'#162631');disk(x+3,258,3,'#162631')}
 // Air hose provides real-device context; the model itself has no mass flow.
 pipe([[306,198],[306,156],[233,156],[233,117]],'#60bde1',6);
 box(212,95,43,23,'#314d62',5);text('AIR',234,111,10,'#d9eef9','center');
 const gap=66+80*(1-V/maxV),mid=471;
 box(454,213,34,56,'#6e8799',5);box(mid-gap/2-13,284,13,90,metal(mid-gap/2-13,13),3);box(mid+gap/2,284,13,90,metal(mid+gap/2,13),3);
 pipe([[470,253],[mid-gap/2-6,290]],'#adbfcc',10);pipe([[470,253],[mid+gap/2+6,290]],'#adbfcc',10);
 box(mid-gap/2,352,13,21,'#172832',2);box(mid+gap/2-13,352,13,21,'#172832',2);
 box(450,371,42,54,'#d29a56',4);line(471,373,471,425,'#e6bd7a',2);box(419,426,105,13,'#536b7c',3);
 callout('Gas chamber',322,181,350,214);callout('Piston + rod',355,307,pistonX+8,241);
 text('PNEUMATIC GRIPPER',90,81,18,'#e2edf5');text('Jaw motion illustrates an actuator linkage',90,503,12,'#91aec3');
 text('Workpiece',440,453,10,'#b8ccdc');
}
function crankPin(pinY,cx=330,cy=412){
 // Solve slider-crank geometry: constant connecting-rod length, single segment.
 const r=55,L=180,D=cy-pinY;
 const c=Math.max(-1,Math.min(1,(D*D+r*r-L*L)/(2*D*r)));
 const theta=Math.acos(c);
 return {x:cx+r*Math.sin(theta),y:cy-r*Math.cos(theta),theta};
}
function engineScene(V,T,color,f){
 workshop();const x=330,head=167,py=head+110*d.volume[0]/maxV+visualStroke(V,110);
 box(230,136,200,182,'#425b70',12);box(253,head,154,139,'#112230',3);
 for(let y=178;y<313;y+=19){box(216,y,22,9,'#6e8799',2);box(423,y,22,9,'#6e8799',2)}
 gasCloud(255,head,150,py-head,color,f,T);
 // Cylinder head, closed valves and spark plug.
 box(227,137,206,27,metal(227,206),5);pipe([[280,126],[280,161]],'#acbdc9',8);pipe([[380,126],[380,161]],'#acbdc9',8);
 box(321,115,18,43,'#c2d4df',3);box(325,105,10,12,'#d1a96b',2);
 // One expansion or contraction segment, not a continuously firing engine.
 box(254,py,152,32,metal(254,152),4);line(256,py+7,404,py+7,'#1b2d3b',3);line(256,py+14,404,py+14,'#1b2d3b',3);
 drawHeatFlow(253,407,head,Math.max(0,py-head),f);
 const pinY=py+10,p=crankPin(pinY);
 disk(330,412,66,'#23384a','#668398');disk(330,412,50,'#142534','#3d596e');
 line(330,412,p.x,p.y,'#a1b9c9',19);disk(p.x,p.y,12,'#c8d8e3','#344f63');
 line(330,pinY,p.x,p.y,'#b1c5d1',15);line(330,pinY,p.x,p.y,'#e3edf3',5);disk(330,pinY,9,'#344e62','#b3cbdc');disk(330,412,12,'#93acbe','#172c3d');
 callout('Spark plug',407,100,334,122);callout('Hot gas chamber',84,182,254,185);callout('Connecting rod',84,338,330,322);
 text('ENGINE CUTAWAY',90,81,18,'#e2edf5');text(V>=d.volume[0]?'Expansion segment: piston drives crank':'Contraction segment: reverse piston motion',90,503,12,'#91aec3');
}
function compressorScene(V,T,color,f){
 workshop();
 // Receiver and wheels: contextual equipment; no tank delivery is calculated.
 box(363,334,201,94,'#427e8a',39);box(387,340,153,13,'#83c5c655',6);
 disk(398,442,20,'#101e2b','#678293');disk(533,442,20,'#101e2b','#678293');
 box(424,317,13,18,'#b9cbd4',2);disk(431,303,18,'#d1dce2','#395567');text('—',431,309,16,'#23394b','center');
 text('RECEIVER TANK',462,386,11,'#cce5e7','center');text('Not modeled',462,405,10,'#accacf','center');
 pipe([[334,168],[494,168],[494,334]],'#a1b7c2',9);
 // Motor and belt are static: this run is thermal contraction, not motor compression.
 box(86,341,116,83,'#5a7082',13);for(let x=98;x<190;x+=14)line(x,354,x,410,'#304a60',4);
 disk(199,382,26,'#314b60','#aec5d3');disk(283,382,36,'#1c3041','#7794a8');
 line(199,356,283,346,'#a6b8c5',3);line(199,408,283,418,'#a6b8c5',3);
 const floorY=312,gasH=d.volume[0]/maxV*123+visualStroke(V,123),py=floorY-gasH;
 box(222,173,125,153,'#59788e',9);box(236,184,98,129,'#0f2332');
 gasCloud(237,py,96,gasH,color,f,T);
 box(234,py-18,102,18,metal(234,102),3);line(235,py-9,335,py-9,'#142c3c',2);
 // Piston rod follows volume. The surrounding motor is a contextual illustration.
 box(278,133,13,Math.max(1,py-151),metal(278,13),2);box(258,126,53,12,metal(258,53),3);
 box(220,310,130,17,metal(220,130),3);
 drawHeatFlow(236,334,py,gasH,f);
 callout('Cylinder cutaway',87,104,237,186);callout('Discharge pipe (context)',360,141,485,168);
 text('COMPRESSOR WORKSHOP',90,81,18,'#e2edf5');text('Thermal chamber analogy · motor inactive · no tank filling',90,503,12,'#91aec3');
}
function drawApplication(V,T,color,f){
 if(d.application==='robot')robotScene(V,T,color,f);
 else if(d.application==='engine')engineScene(V,T,color,f);
 else compressorScene(V,T,color,f);
}

function draw(f){
 ctx.setTransform(canvas.width/1000,0,0,canvas.height/540,0,0);ctx.clearRect(0,0,1000,540);
 const T=sample(d.temperature,f),V=sample(d.volume,f),P=sample(d.pressure_kpa,f),t=f*duration;
 const pistonTravel=(V-d.volume[0])/d.area;
 const gasHeight=Math.max(0,initialGasHeight+pistonTravel*pixelsPerMeter),y=floor-gasHeight;
 const warm=Math.max(0,Math.min(1,(T-250)/400));
 const color=`rgb(${Math.round(65+warm*180)},${Math.round(174-warm*45)},${Math.round(233-warm*145)})`;
 if(d.application){drawApplication(V,T,color,f)}else{
 // Floor and shadow.
 const sh=ctx.createRadialGradient(350,475,8,350,475,240);sh.addColorStop(0,'#0009');sh.addColorStop(1,'#0000');box(90,445,510,62,sh);
 line(65,476,555,476,'#2d4152');
 // Rear casing, top gland, and the rod as one rigid moving assembly.
 box(192,110,308,334,'#152532',16);box(202,120,288,312,'#233e50',6);
 box(189,109,314,24,metal(189,314),5);
 // Transparent chamber with gas and subtle temperature glow.
 box(left,133,right-left,296,'#0d1d29');
 const gas=ctx.createLinearGradient(left,y,right,floor);gas.addColorStop(0,'#182a38');gas.addColorStop(1,color);
 ctx.save();ctx.beginPath();ctx.rect(left,y,right-left,gasHeight);ctx.clip();
 ctx.globalAlpha=.52;box(left,y,right-left,gasHeight,gas);ctx.globalAlpha=1;
 // Fixed dot count illustrates fixed gas mass; velocities persist between wall reflections.
 for(let i=0;i<48;i++){
  const [u,v]=particlePosition(i,f);
  const px=left+9+u*(right-left-18),py=y+5+v*Math.max(0,gasHeight-10);
  ctx.fillStyle=i%4===0?'#effaff':color;ctx.shadowBlur=6;ctx.shadowColor=color;ctx.beginPath();ctx.arc(px,py,2.2,0,Math.PI*2);ctx.fill();
 }ctx.restore();ctx.shadowBlur=0;
 // Piston crown, skirt and sealing rings move together.
 box(208,y-27,276,27,metal(208,276),4);
 line(210,y-19,482,y-19,'#1c2d39',3);line(210,y-8,482,y-8,'#1c2d39',3);line(211,y-26,481,y-26,'#f4fbff',1.5);
 // Thick steel cylinder walls stay fixed in place.
 box(190,130,21,309,metal(190,21),3);box(481,130,21,309,metal(481,21),3);
 box(183,431,326,24,metal(183,326),5);box(172,455,348,17,'#3b5060',4);
 for(const x of [200,492]){box(x-5,438,10,10,'#132635',2);line(x-3,443,x+3,443,'#a9bcc9')}
 // Fixed rod guide, then the moving rod, collar, and constant load.
 box(314,109,64,24,metal(314,64),4);box(335,109,22,24,'#142534',3);
 box(302,y-164,88,32,metal(302,88),5);box(309,y-132,74,22,metal(309,74),5);
 box(336,y-112,20,121,metal(336,20),3);line(341,y-106,341,y-7,'#fff7',2);
 text('CONSTANT LOAD',346,y-143,8,'#142534','center');
 // Glass reflections.
 const glass=ctx.createLinearGradient(214,0,280,0);glass.addColorStop(0,'#e4f7ff15');glass.addColorStop(.5,'#e4f7ff04');glass.addColorStop(1,'#e4f7ff00');box(215,137,62,288,glass);
 // Initial boundary and dimension scale.
 const initialY=floor-initialGasHeight;
 ctx.setLineDash([5,5]);line(214,initialY,478,initialY,'#b1cfdf66');ctx.setLineDash([]);
 text('INITIAL',162,initialY+4,10,'#8ba6b9','right');line(170,initialY,188,initialY,'#698397');
 line(541,133,541,floor,'#465d71');
 for(let i=0;i<=5;i++){const yy=floor-i*chamberHeight/5;line(536,yy,546,yy,'#8099ae');text((i*maxV/5/d.area).toFixed(2),554,yy+4,11,'#8da8bc')}
 text('HEIGHT / m',536,103,10,'#8da8bc');
 // Heat crosses the side walls. Arrow direction follows Q's sign convention.
 box(245,482,201,32,'#172a3a',8);
 text(heating?'HEAT IN':cooling?'HEAT OUT':'NO HEAT TRANSFER',345,503,11,accent,'center');
 drawHeatFlow(190,502,y,gasHeight,f);
 }
 // Live instrumentation panel.
 box(627,41,329,459,'#101e2bee',16);text('LIVE INSTRUMENTS',652,73,11,'#83dacb');
 line(651,91,930,91,'#2c4153');
 value('Temperature',T.toFixed(2),'K',651,120);value('Absolute pressure',P.toFixed(1),'kPa · isobaric',810,120);
 value('Gas volume',V.toFixed(4),'m³',651,213);value('Piston travel',pistonTravel.toFixed(3),'m · ΔV / A',810,213);
 line(651,290,930,290,'#2c4153');
 value('Heat Q',(sample(d.heat_j,f)/1000).toFixed(2),'kJ · positive into gas',651,321);
 value('Work W',(sample(d.work_j,f)/1000).toFixed(2),'kJ · positive by gas',651,414);
 if(!d.application){text('CLOSED SYSTEM',70,41,11,'#83dacb');text('Constant-pressure / isobaric',70,65,16,'#d7e6f1')}else{text('REAL DEVICE / SIMPLIFIED THERMAL MODEL',70,41,11,'#83dacb')}
 clock.textContent=`${t.toFixed(1)} / ${duration.toFixed(1)} s`;
 seek.value=Math.round(f*1000);
}
function buttonLabel(){toggle.textContent=playing?'Pause':progress>=1?'Play again':'Play'}
toggle.onclick=()=>{if(progress>=1)progress=0;playing=!playing;last=null;buttonLabel();draw(progress)};
document.getElementById('replay').onclick=()=>{progress=0;playing=true;last=null;buttonLabel();draw(0)};
seek.oninput=()=>{progress=Number(seek.value)/1000;playing=false;last=null;buttonLabel();draw(progress)};
function frame(now){if(playing){if(last!==null)progress=Math.min(1,progress+(now-last)/12000*Number(document.getElementById('speed').value));draw(progress);if(progress>=1){playing=false;buttonLabel()}}last=now;requestAnimationFrame(frame)}
document.addEventListener('visibilitychange',()=>{last=null});
buttonLabel();draw(0);requestAnimationFrame(frame);
</script></body></html>'''
    components.html(html.replace("__SIMULATION_DATA__", json.dumps(payload, allow_nan=False)), height=780, scrolling=True)


def show_results(result: dict, mission: dict | None = None, free_targets: dict | None = None, previous: dict | None = None) -> None:
    st.markdown("## Simulation results")
    a, b, c, d = st.columns(4)
    a.metric("Gas mass", f"{result['mass']:.4f} kg")
    b.metric("Final temperature", f"{result['temperature'][-1]:.2f} K")
    c.metric("Final volume", f"{result['volume'][-1]:.4f} m³")
    d.metric("Heat transfer", f"{result['heat_j'] / 1000:.2f} kJ")

    if mission is not None or free_targets is not None:
        ok, status = mission_passed(result, mission, free_targets or {})
        if ok:
            st.success(status)
        else:
            st.warning(status)
    else:
        st.info("Application example complete. The simulator shows the ideal-gas heating/cooling trend for comparison.")

    if mission is not None:
        show_rescue_feedback(result, mission)

    with st.expander("Energy balance details", expanded=True):
        energy_cols = st.columns(4)
        energy_cols[0].metric("Heat transfer Q", f"{result['heat_j'] / 1000:.3f} kJ")
        energy_cols[1].metric("Boundary work W", f"{result['work_j'] / 1000:.3f} kJ")
        energy_cols[2].metric("Change in internal energy ΔU", f"{result['delta_u_j'] / 1000:.3f} kJ")
        energy_cols[3].metric("Energy balance error", f"{result['energy_error_j']:.4g} J")

    show_piston_animation(result)
    show_charts(result, previous)


def page_header(page: str) -> None:
    if st.button("← Main Menu", key=f"back_{page}"):
        st.session_state.page = "Main Menu"
        st.session_state.result = None
        st.rerun()
    descriptions = {
        "Free Play": ("Experiment", "Set your starting conditions, add or remove heat, and compare what changes from one run to the next."),
        "Mission Modes": ("Challenge", "Aurora is stranded. Repair four ship systems, unlock launch, and rescue the crew."),
        "Real Applications": ("Connect", "Explore familiar machines, watch their moving parts, and connect the model to engineering."),
    }
    tag, description = descriptions.get(page, ("Virtual lab", "Explore energy in motion."))
    st.markdown(f'<div class="lab-page-tag">{escape(tag)}</div>', unsafe_allow_html=True)
    st.title(page)
    st.markdown(f'<div class="lab-page-copy">{escape(description)}</div>', unsafe_allow_html=True)


def run_page(
    page: str,
    defaults: dict,
    mission: dict | None = None,
    app_info: dict | None = None,
    check_free_play_targets: bool = True,
) -> None:
    if app_info:
        explain_application(app_info)

    inputs = input_form(page.lower().replace(" ", "_"), defaults, mission)
    if inputs:
        if mission is not None:
            attempts = st.session_state.setdefault("mission_attempts", {})
            attempts[mission["name"]] = attempts.get(mission["name"], 0) + 1
        try:
            new_result = calculate(inputs)
            if app_info:
                new_result["application_scene"] = app_info["scene"]
            remember_run(page, new_result)
            st.session_state.result = new_result
            st.session_state.result_context = {
                "mission": mission,
                "targets": (
                    {
                        "target_volume": inputs["target_volume"],
                        "max_temperature": inputs["max_temperature"],
                    }
                    if mission is None and check_free_play_targets
                    else None
                ),
            }
            if record_mission_win(new_result, mission):
                st.toast(f"Badge earned: {CAMPAIGN[mission['name']]['badge']} · +100 XP", icon="🏅")
                if campaign_count() == len(MISSIONS):
                    st.balloons()
                    st.success("All missions cleared! +200 bonus XP · Mission Commander and Aurora Gold unlocked.")
        except ValueError as exc:
            st.error(str(exc))
            st.session_state.result = None

    result = st.session_state.result
    if result is not None:
        context = st.session_state.get("result_context", {})
        previous = st.session_state.get("run_history", {}).get(page, {}).get("previous")
        show_results(result, context.get("mission"), context.get("targets"), previous)


def main() -> None:
    apply_theme()
    init_state()
    apply_campaign_theme()
    show_brand()
    page = st.session_state.page

    if page == "Main Menu":
        show_main_menu()
        return

    page_header(page)

    if page == "Free Play":
        run_page(
            "Free Play",
            {"pressure": 200.0, "volume": 0.100, "temperature": 300.0, "rate": 1000.0, "duration": 60.0},
        )
    elif page == "Mission Modes":
        campaign_slot = st.container()
        mission_name = st.selectbox(
            "Choose a ship system to fix", list(MISSIONS), key="selected_mission", on_change=clear_previous_result,
            format_func=lambda name: f"{RESCUE_SYSTEMS[name]['title']} · {name}"
        )
        brief_slot = st.container()
        mission = dict(MISSIONS[mission_name])
        mission["name"] = mission_name
        run_page(
            mission_name,
            {
                "pressure": mission["default_pressure"],
                "volume": 0.100,
                "temperature": 300.0,
                "rate": mission["default_rate"],
                "duration": 60.0,
            },
            mission=mission,
        )
        with brief_slot:
            show_mission_brief(mission_name)
        with campaign_slot:
            show_campaign()
    elif page == "Real Applications":
        application_name = st.selectbox(
            "Choose an application", list(APPLICATIONS), key="selected_application", on_change=clear_previous_result
        )
        application = APPLICATIONS[application_name]
        defaults = {
            "pressure": application["defaults"]["pressure"],
            "volume": application["defaults"]["volume"],
            "temperature": application["defaults"]["temperature"],
            "rate": application["defaults"]["rate"],
            "duration": application["defaults"]["duration"],
        }
        run_page(
            f"Real Applications — {application_name}",
            defaults,
            app_info=application,
            check_free_play_targets=False,
        )


if __name__ == "__main__":
    main()

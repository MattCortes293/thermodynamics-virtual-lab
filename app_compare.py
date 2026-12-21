"""Thermodynamics Virtual Lab: Streamlit version of Matthew's MATLAB app."""

from __future__ import annotations

import json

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

R_AIR = 287.0  # J/(kg K)
CP_AIR = 1005.0  # J/(kg K)
CV_AIR = 718.0  # J/(kg K)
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
            "This lab instead models a fixed mass of air at constant pressure."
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
            "This app keeps pressure constant, so use this example to explore piston-cylinder "
            "states rather than to size a compressor."
        ),
    },
}


def init_state() -> None:
    if "page" not in st.session_state:
        st.session_state.page = "Main Menu"
    if "result" not in st.session_state:
        st.session_state.result = None


def clear_previous_result() -> None:
    st.session_state.result = None


def show_main_menu() -> None:
    st.title("Thermodynamics Virtual Lab")
    st.write("Explore how heat transfer changes the temperature and volume of air in a piston-cylinder.")
    st.markdown("### Choose a mode")

    cards = st.columns(3)
    options = [
        ("Free Play", "Choose your own starting conditions and heat rate."),
        ("Mission Modes", "Try four challenges with fixed goals."),
        ("Real Applications", "Explore piston-cylinder examples from engineering."),
    ]
    for column, (name, description) in zip(cards, options):
        with column:
            st.subheader(name)
            st.write(description)
            if st.button(f"Open {name}", key=f"menu_{name}", use_container_width=True):
                st.session_state.page = name
                st.session_state.result = None
                st.rerun()

    with st.expander("What this model assumes"):
        st.markdown(
            """
            - Air behaves as an ideal gas with constant specific heats.
            - The system contains a fixed mass of air; leakage and flow are not modeled.
            - Pressure is held at the selected starting pressure.
            - Heating or cooling occurs at a constant rate.
            - The piston drawing is illustrative; its area is assumed to be 0.10 m².
            """
        )


def input_form(prefix: str, defaults: dict[str, float], mission: dict | None = None) -> dict | None:
    with st.form(f"inputs_{prefix}"):
        st.markdown("### Starting conditions and run settings")
        col1, col2, col3 = st.columns(3)
        with col1:
            pressure = st.number_input(
                "Initial pressure (kPa)", min_value=1.0, value=float(defaults["pressure"]), step=10.0, key=f"{prefix}_p"
            )
            volume = st.number_input(
                "Initial volume (m³)", min_value=0.0001, value=float(defaults["volume"]), format="%.4f", key=f"{prefix}_v"
            )
        with col2:
            temperature = st.number_input(
                "Initial temperature (K)", min_value=1.0, value=float(defaults["temperature"]), step=10.0, key=f"{prefix}_t"
            )
            heat_rate = st.number_input(
                "Heating/cooling rate (W; negative cools)", value=float(defaults["rate"]), step=50.0, key=f"{prefix}_qdot"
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
            st.info(f"Mission goal: {mission['description']} Starting conditions, heat rate, and run time are adjustable; mission targets stay fixed.")
        elif prefix == "free_play":
            st.caption("Free Play targets are optional checks. Change them to set your own goal.")

        submitted = st.form_submit_button("Run simulation", type="primary", use_container_width=True)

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
    p_pa = data["pressure_kpa"] * 1000.0
    v1 = data["volume_m3"]
    t1 = data["temperature_k"]
    qdot = data["heat_rate_w"]
    duration = data["duration_s"]

    mass = p_pa * v1 / (R_AIR * t1)
    time = np.linspace(0.0, duration, 101)
    temperature = t1 + qdot * time / (mass * CP_AIR)
    if np.any(temperature <= 0):
        raise ValueError("Cooling would bring the gas to 0 K or below. Use a smaller cooling rate or shorter run time.")

    volume = mass * R_AIR * temperature / p_pa
    pressure = np.full_like(time, data["pressure_kpa"])
    heat_j = qdot * duration
    work_j = p_pa * (volume[-1] - v1)
    delta_u_j = mass * CV_AIR * (temperature[-1] - t1)
    energy_error_j = heat_j - work_j - delta_u_j

    return {
        "mass": mass,
        "time": time,
        "temperature": temperature,
        "volume": volume,
        "pressure_kpa": pressure,
        "heat_j": heat_j,
        "work_j": work_j,
        "delta_u_j": delta_u_j,
        "energy_error_j": energy_error_j,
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
    return ok, "Mission passed!" if ok else "Mission not passed yet. Change the starting conditions or run settings and try again."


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
            ("Pressure vs. time", "time", "pressure_kpa", "Time (s)", "Pressure (kPa)"),
            ("Temperature vs. time", "time", "temperature", "Time (s)", "Temperature (K)"),
            ("Volume vs. time", "time", "volume", "Time (s)", "Volume (m³)"),
            ("Pressure–volume diagram", "volume", "pressure_kpa", "Volume (m³)", "Pressure (kPa)"),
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
    st.markdown("### Piston-cylinder in motion")
    st.caption("Cutaway view · fixed mass of air · constant pressure. Gas color and particles are illustrative; piston height follows V/A. Playback time is compressed.")
    payload = {
        key: np.asarray(result[key], dtype=float).tolist()
        for key in ("time", "temperature", "volume", "pressure_kpa")
    }
    payload["rate"] = float(result["heat_rate_w"])
    payload["area"] = PISTON_AREA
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
<p class="note">Drag the timeline to inspect any instant. Particle motion represents molecular activity, not individual tracked air molecules. The cylinder display rescales between runs.</p>
</main><script>
'use strict';
const d=__SIMULATION_DATA__;
const canvas=document.getElementById('scene'),ctx=canvas.getContext('2d');
const seek=document.getElementById('seek'),toggle=document.getElementById('toggle'),clock=document.getElementById('clock');
const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches;
let playing=!reduced, progress=0, last=null;
const duration=d.time[d.time.length-1], maxV=Math.max(...d.volume)*1.22;
// All frames use one fixed volume-to-height scale: zero volume is at the floor.
const floor=429, chamberHeight=303, left=211, right=481;
const heating=d.rate>0,cooling=d.rate<0;
const accent=heating?'#ffac69':cooling?'#72cbff':'#9ddbcf';
document.getElementById('state').textContent=heating?'HEATING / EXPANDING':cooling?'COOLING / CONTRACTING':'THERMAL EQUILIBRIUM';
document.getElementById('state').style.color=accent;
function sample(a,f){const x=f*(a.length-1),i=Math.floor(x);return a[i]+(a[Math.min(i+1,a.length-1)]-a[i])*(x-i)}
function box(x,y,w,h,fill,r=0){ctx.fillStyle=fill;ctx.beginPath();ctx.roundRect(x,y,w,h,r);ctx.fill()}
function line(x,y,x2,y2,c,w=1){ctx.strokeStyle=c;ctx.lineWidth=w;ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x2,y2);ctx.stroke()}
function text(s,x,y,size=13,color='#b7c9d8',align='left'){ctx.font=`${size}px system-ui,sans-serif`;ctx.fillStyle=color;ctx.textAlign=align;ctx.fillText(s,x,y)}
function metal(x,w){const g=ctx.createLinearGradient(x,0,x+w,0);g.addColorStop(0,'#344858');g.addColorStop(.24,'#a6b7c4');g.addColorStop(.45,'#e3edf2');g.addColorStop(.6,'#7e94a5');g.addColorStop(1,'#283c4b');return g}
function arrow(x,y,x2,y2,color){line(x,y,x2,y2,color,2);const a=Math.atan2(y2-y,x2-x);line(x2,y2,x2-8*Math.cos(a-.5),y2-8*Math.sin(a-.5),color,2);line(x2,y2,x2-8*Math.cos(a+.5),y2-8*Math.sin(a+.5),color,2)}
function value(label,v,unit,x,y){text(label.toUpperCase(),x,y,11,'#88a0b6');text(v,x,y+34,29,'#eff7ff');text(unit,x,y+54,12,'#8eaac0')}
function reflect(t){const f=((t%2)+2)%2;return f<=1?f:2-f}
function draw(f){
 ctx.setTransform(canvas.width/1000,0,0,canvas.height/540,0,0);ctx.clearRect(0,0,1000,540);
 const T=sample(d.temperature,f),V=sample(d.volume,f),P=sample(d.pressure_kpa,f),t=f*duration;
 const gasHeight=V/maxV*chamberHeight,y=floor-gasHeight;
 const warm=Math.max(0,Math.min(1,(T-250)/400));
 const color=`rgb(${Math.round(65+warm*180)},${Math.round(174-warm*45)},${Math.round(233-warm*145)})`;
 // Floor and shadow.
 const sh=ctx.createRadialGradient(350,475,8,350,475,240);sh.addColorStop(0,'#0009');sh.addColorStop(1,'#0000');box(90,445,510,62,sh);
 line(65,476,555,476,'#2d4152');
 // Rear casing, top gland, and the rod as one rigid moving assembly.
 box(192,110,308,334,'#152532',16);box(202,120,288,312,'#233e50',6);
 box(328,y-112,36,121,metal(328,36),3);line(335,y-106,335,y-7,'#fff7',2);
 box(309,y-132,74,22,metal(309,74),5);
 box(189,109,314,24,metal(189,314),5);
 // Transparent chamber with gas and subtle temperature glow.
 box(left,133,right-left,296,'#0d1d29');
 const gas=ctx.createLinearGradient(left,y,right,floor);gas.addColorStop(0,'#182a38');gas.addColorStop(1,color);
 ctx.save();ctx.beginPath();ctx.rect(left,y,right-left,gasHeight);ctx.clip();
 ctx.globalAlpha=.52;box(left,y,right-left,gasHeight,gas);ctx.globalAlpha=1;
 // A constant particle count illustrates the fixed gas mass; speed rises with sqrt(T).
 const travel=f*16*Math.sqrt(Math.max(1,(T+d.temperature[0])/2)/300);
 for(let i=0;i<48;i++){
  const u=reflect(i*.618034+travel*(.34+(i%7)*.055)*(i%2?1:-1));
  const v=reflect(i*.414214+travel*(.27+(i%5)*.06)*(i%3?1:-1));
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
 // Glass reflections.
 const glass=ctx.createLinearGradient(214,0,280,0);glass.addColorStop(0,'#e4f7ff15');glass.addColorStop(.5,'#e4f7ff04');glass.addColorStop(1,'#e4f7ff00');box(215,137,62,288,glass);
 // Initial boundary and dimension scale.
 const initialY=floor-d.volume[0]/maxV*chamberHeight;
 ctx.setLineDash([5,5]);line(214,initialY,478,initialY,'#b1cfdf66');ctx.setLineDash([]);
 text('INITIAL',162,initialY+4,10,'#8ba6b9','right');line(170,initialY,188,initialY,'#698397');
 line(541,133,541,floor,'#465d71');
 for(let i=0;i<=5;i++){const yy=floor-i*chamberHeight/5;line(536,yy,546,yy,'#8099ae');text((i*maxV/5/d.area).toFixed(2),554,yy+4,11,'#8da8bc')}
 text('HEIGHT / m',536,103,10,'#8da8bc');
 // Direction of heat transfer, using the same sign convention as Q.
 box(245,482,201,32,'#172a3a',8);
 text(heating?'HEAT IN':cooling?'HEAT OUT':'NO HEAT TRANSFER',345,503,11,accent,'center');
 if(d.rate!==0){for(let i=0;i<3;i++){const phase=(f*9+i/3)%1, xx=280+i*65;
 const yy=heating?475-phase*34:448+phase*30;
 ctx.globalAlpha=.35+.65*Math.sin(Math.PI*phase);arrow(xx,yy,xx,yy+(heating?-19:19),accent);ctx.globalAlpha=1;
 }}
 // Live instrumentation panel.
 box(627,41,329,459,'#101e2bee',16);text('LIVE INSTRUMENTS',652,73,11,'#83dacb');
 line(651,91,930,91,'#2c4153');
 value('Temperature',T.toFixed(2),'K',651,120);value('Pressure',P.toFixed(1),'kPa · constant',810,120);
 value('Gas volume',V.toFixed(4),'m³',651,213);value('Piston travel',((V-d.volume[0])/d.area).toFixed(3),'m from initial',810,213);
 line(651,290,930,290,'#2c4153');
 value('Heat Q',(d.rate*t/1000).toFixed(2),'kJ · into gas is positive',651,321);
 value('Work W',(P*(V-d.volume[0])).toFixed(2),'kJ · expansion is positive',651,414);
 text('CLOSED SYSTEM',70,41,11,'#83dacb');text('Constant-pressure piston',70,65,16,'#d7e6f1');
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
    st.title(page)


def run_page(
    page: str,
    defaults: dict,
    mission: dict | None = None,
    app_info: dict | None = None,
    check_free_play_targets: bool = True,
) -> None:
    if app_info:
        st.write(app_info["summary"])
        st.info(app_info["model_note"])

    inputs = input_form(page.lower().replace(" ", "_"), defaults, mission)
    if inputs:
        try:
            new_result = calculate(inputs)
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
        except ValueError as exc:
            st.error(str(exc))
            st.session_state.result = None

    result = st.session_state.result
    if result is not None:
        context = st.session_state.get("result_context", {})
        previous = st.session_state.get("run_history", {}).get(page, {}).get("previous")
        show_results(result, context.get("mission"), context.get("targets"), previous)


def main() -> None:
    init_state()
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
        mission_name = st.selectbox(
            "Choose a mission", list(MISSIONS), key="selected_mission", on_change=clear_previous_result
        )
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

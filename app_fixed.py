"""Thermodynamics Virtual Lab: Streamlit version of Matthew's MATLAB app."""

from __future__ import annotations

import time as clock

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.patches import Rectangle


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


def show_charts(result: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), constrained_layout=True)
    t = result["time"]
    axes[0, 0].plot(t, result["pressure_kpa"], color="#2563eb", linewidth=2)
    axes[0, 0].set(title="Pressure vs. Time", xlabel="Time (s)", ylabel="Pressure (kPa)")
    axes[0, 1].plot(t, result["temperature"], color="#dc5a38", linewidth=2)
    axes[0, 1].set(title="Temperature vs. Time", xlabel="Time (s)", ylabel="Temperature (K)")
    axes[1, 0].plot(t, result["volume"], color="#16846b", linewidth=2)
    axes[1, 0].set(title="Volume vs. Time", xlabel="Time (s)", ylabel="Volume (m³)")
    axes[1, 1].plot(result["volume"], result["pressure_kpa"], color="#7c3aed", linewidth=2)
    axes[1, 1].set(title="Pressure-Volume Diagram", xlabel="Volume (m³)", ylabel="Pressure (kPa)")
    for ax in axes.flat:
        ax.grid(True, alpha=0.25)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def show_piston_animation(result: dict) -> None:
    st.markdown("### Heating and cooling piston animation")
    st.caption("Heating expands the gas and moves the piston up. Cooling contracts the gas and moves it down.")
    slot = st.empty()
    fig, ax = plt.subplots(figsize=(4.2, 5.1))
    ax.set_xlim(0, 1)
    max_height = max(1.15 * float(np.max(result["volume"]) / PISTON_AREA), 0.25)
    ax.set_ylim(0, max_height)
    ax.set_xticks([])
    ax.set_ylabel("Illustrative piston height (m)")
    ax.set_title("Piston-Cylinder")
    ax.plot([0.1, 0.1], [0, max_height], color="#30343b", linewidth=4)
    ax.plot([0.9, 0.9], [0, max_height], color="#30343b", linewidth=4)
    ax.plot([0.1, 0.9], [0, 0], color="#30343b", linewidth=4)
    gas = Rectangle((0.16, 0.02), 0.68, 0.1, facecolor="#76b9e8", edgecolor="none", alpha=0.9)
    piston = Rectangle((0.1, 0.07), 0.8, 0.06, facecolor="#606771", edgecolor="#20242a", linewidth=1.5)
    ax.add_patch(gas)
    ax.add_patch(piston)
    readout = ax.text(0.5, 0.98, "", transform=ax.transAxes, ha="center", va="top", fontsize=9)
    fig.tight_layout()

    indices = np.linspace(0, len(result["time"]) - 1, 36, dtype=int)
    for index in indices:
        h = float(result["volume"][index] / PISTON_AREA)
        gas.set_height(max(h - 0.04, 0.01))
        piston.set_y(max(h - 0.03, 0.02))
        readout.set_text(
            f"Time: {result['time'][index]:.1f} s    "
            f"T: {result['temperature'][index]:.1f} K    "
            f"V: {result['volume'][index]:.4f} m³"
        )
        slot.pyplot(fig, use_container_width=False)
        clock.sleep(0.035)
    plt.close(fig)


def show_results(result: dict, mission: dict | None = None, free_targets: dict | None = None) -> None:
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

    show_charts(result)
    show_piston_animation(result)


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
            st.session_state.result = calculate(inputs)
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
        show_results(result, context.get("mission"), context.get("targets"))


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

def build_payload(
    mode: str,
    time_array,
    # body_data,
    propagation_duration: float,
    propagation_timestep: float,
    interval
) -> dict:
    if(len(interval) == 0):
        return{
            "mode": mode,
            "propagation": {
                "start_utc": time_array[0].utc_datetime().isoformat(),
                "duration_s": propagation_duration,
                "timestep_s": propagation_timestep,
                "epochs": len(time_array),
            },
            "quaternion_convention": "scalar-first",
            "safe_window" :"now safe window is there",
        }
    else:
        return {
            "mode": mode,
            "propagation": {
                "start_utc": time_array[0].utc_datetime().isoformat(),
                "duration_s": propagation_duration,
                "timestep_s": propagation_timestep,
                "epochs": len(time_array),
            },
            "quaternion_convention": "scalar-first",
            # "summary": {
            #     "availability_percent": body_data["availability"],
            #     "total_safe_windows": body_data.get("safe_windows_count", 0),
            #     "longest_safe_window_s": body_data.get("longest_window_s", 0),
            #     "blinded_by": body_data.get("blinded_by", {}),
            # },
            "safe_window":interval
        }
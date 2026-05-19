from importlib import import_module


def _describe_mediapipe_package():
    try:
        import mediapipe as mp
    except ImportError as exc:
        return f"mediapipe import failed: {exc}"

    attrs = [name for name in dir(mp) if not name.startswith("_")]
    preview = ", ".join(attrs[:40])
    return (
        f"mediapipe module={mp!r}, file={getattr(mp, '__file__', None)}, "
        f"version={getattr(mp, '__version__', None)}, attrs=[{preview}]"
    )


def get_pose_module():
    try:
        import mediapipe as mp

        solutions = getattr(mp, "solutions", None)
        pose_module = getattr(solutions, "pose", None) if solutions is not None else None
        if pose_module is not None:
            return pose_module
    except ImportError:
        pass

    candidates = (
        "mediapipe.python.solutions.pose",
        "mediapipe.solutions.pose",
    )
    errors = []
    for module_name in candidates:
        try:
            return import_module(module_name)
        except ImportError as exc:
            errors.append(f"{module_name}: {exc}")

    raise ImportError(
        "Cannot import MediaPipe Pose. This project needs the classic MediaPipe "
        "solutions API, which is not present in newer MediaPipe packages such as "
        "0.10.31+. Pin an older release in your active conda env, for example:\n"
        "  python -m pip uninstall -y mediapipe\n"
        "  python -m pip install \"mediapipe==0.10.21\"\n"
        "Import attempts:\n  "
        + "\n  ".join(errors)
        + "\nDetected package:\n  "
        + _describe_mediapipe_package()
    )


def get_pose_connections():
    return get_pose_module().POSE_CONNECTIONS

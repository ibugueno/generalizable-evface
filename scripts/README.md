# Script organization

The executable scripts are grouped by workflow:

```text
scripts/
├── data/
│   ├── download_facevent.py
│   ├── create_facevent_splits.py
│   ├── preprocess_facevent.py
│   ├── cache_rgb_frames.py
│   ├── generate_representations.py
│   ├── build_temporal_tencode_manifest.py
│   ├── sample_manifest.py
│   └── manifest utilities
├── reconstruction/
│   ├── train_reconstruction.py
│   ├── predict_reconstruction.py
│   └── make_reconstruction_videos.py
└── teacher_student/
    ├── train_teacher_student.py
    ├── train_grayscale_teacher_student.py
    ├── train_*_conditioned_teacher_student.py
    ├── export_event_teacher.py
    ├── make_*reconstruction_videos.py
    └── enhanced/
        ├── train_grayscale_residual_teacher_student.py
        ├── make_grayscale_residual_reconstruction_videos.py
        ├── train_temporal_grayscale_residual_teacher_student.py
        └── make_temporal_grayscale_residual_reconstruction_videos.py
```

Use paths relative to the repository root, for example:

```bash
python scripts/data/preprocess_facevent.py ...
python scripts/teacher_student/train_grayscale_teacher_student.py ...
python scripts/teacher_student/train_grayscale_conditioned_teacher_student.py ...
```

The package `__init__.py` files make the groups importable for tests and for
the small wrapper entry points. Run commands from the repository root so that
the `scripts.*` imports resolve consistently inside and outside Docker.

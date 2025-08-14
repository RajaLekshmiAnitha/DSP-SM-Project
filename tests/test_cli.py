from dsp_sm.cli import build_parser, main


def test_version_command_prints_package_version(capsys) -> None:
    main(["version"])

    captured = capsys.readouterr()
    assert captured.out.strip()


def test_predict_parser_accepts_audio_and_model_paths() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "predict",
            "sample.wav",
            "--model-path",
            "models/mlp_combined_8.joblib",
            "--no-preprocess",
        ]
    )

    assert args.command == "predict"
    assert str(args.audio_path) == "sample.wav"
    assert args.no_preprocess is True

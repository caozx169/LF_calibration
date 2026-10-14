from pipelines.run_checkerboard_preprocess import main


if __name__ == '__main__':
    import sys
    if len(sys.argv) == 1:
        sys.argv = [sys.argv[0], '--config', 'configs.dataset_20251222']
    main()

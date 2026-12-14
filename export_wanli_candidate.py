"""Export WANLI model using the shared export checks and fixed validation threshold."""
import export_anli_candidate as exporter


if __name__ == '__main__':
    exporter.RUN = exporter.ROOT / 'training_runs/wanli_pilot_run1'
    exporter.SOURCE = exporter.RUN / 'model'
    exporter.OUT = exporter.RUN / 'onnx_export'
    exporter.THRESHOLD = .60
    exporter.COMPARISONS = [
        ('wanli_test', 'wanli_test_comparison.json'),
        ('hans', 'hans_comparison.json'),
        ('reviewed_diagnostics', 'reviewed_diagnostics_comparison.json'),
    ]
    exporter.main()

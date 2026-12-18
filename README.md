# Genuine software execution evidence

The PNG files were captured from the actual Flask application running with the supplied Milestone 2 PyTorch checkpoint, through a Chromium browser. They are not mockups or AI-generated screenshots.

- 01_transaction_input.png — loaded synthetic input before prediction.
- 02_prediction_result.png — real prediction for the anomalous simulation.
- 03_invalid_input.png — server-handled missing field.
- 04_batch_results.png — actual three-row CSV results.
- 05_model_information.png — architecture and original notebook validation metrics.
- browser_test_log.txt — real HTTP responses and automated browser assertions.
- test_results.md and test_results.json — actual checkpoint-reference parity, smoke tests, invalid input and CPU timing.

The screenshot CPU times are single requests and may differ from the median of 100 warm checks. Rerun on your own laptop and retain your own evidence for submission.

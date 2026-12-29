# safesight-edge

The on-site part of SafeSight: reads cameras, finds safety events, blurs faces, and writes
events (JSON + snapshot + clip) to a local outbox. See the main [README](../README.md).

```bash
pip install -e ".[dev]"
safesight-edge demo
pytest -q
```

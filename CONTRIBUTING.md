# Contributing to wonderkid-forge

Thank you for contributing to `wonderkid-forge`.

## Local Verification
```bash
pip install -e ".[dev]"
pytest -q
python3 -B -O -W error -m unittest tests/test_community_health_profile.py -v
```

## License
All contributions are licensed under the MIT License in `LICENSE`.

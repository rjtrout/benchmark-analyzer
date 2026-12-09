.PHONY: test lint

# Every test, the golden ones included: they read the stored transcripts in artifacts/.
test:
	uv run pytest

lint:
	uv run ruff check src tests

IMAGE_NAME ?= yubi-p2
OUT_DIR ?= $(CURDIR)/out

.PHONY: run test docker-build docker-run

run:
	uv run yubi-val run --output-dir ./out

test:
	uv run yubi-val self-check

docker-build:
	docker build -t $(IMAGE_NAME) .

docker-run: docker-build
	mkdir -p "$(OUT_DIR)"
	docker run --rm -v "$(OUT_DIR):/out" $(IMAGE_NAME) run --output-dir /out

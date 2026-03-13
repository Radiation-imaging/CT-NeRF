.PHONY: build clean build-f

build:
	python setup.py build_ext --inplace

clean:
	rm -f *.so
	rm -rf build/

build-f: clean build

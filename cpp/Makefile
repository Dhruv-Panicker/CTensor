# ---- config ----
CXXFLAGS := -std=c++20 -Wall -Wextra -g -Iinclude

BUILD   := build
HEADERS := $(wildcard include/*.hpp)

# tests/test_*.cpp must exit 0
# tests/fail_*.cpp must exit non-zero (error-path tests, like the C mismatch tests)
PASS_SRC := $(wildcard tests/test_*.cpp)
FAIL_SRC := $(wildcard tests/fail_*.cpp)
PASS_BIN := $(PASS_SRC:tests/%.cpp=$(BUILD)/%)
FAIL_BIN := $(FAIL_SRC:tests/%.cpp=$(BUILD)/%)

# ---- targets ----
.PHONY: all test memcheck clean

all: $(PASS_BIN) $(FAIL_BIN)

# each test is one .cpp file built into build/<name>, rebuilt if any header changes
$(BUILD)/%: tests/%.cpp $(HEADERS)
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

# build and run all tests, stop at the first failure
test: $(PASS_BIN) $(FAIL_BIN)
	@for t in $(PASS_BIN); do \
		echo "== $$t"; ./$$t || exit 1; \
	done
	@for t in $(FAIL_BIN); do \
		echo "== $$t (expect error message + non-zero exit)"; \
		if ./$$t; then echo "[FAIL] $$t did not exit non-zero"; exit 1; \
		else echo "[PASS] $$t exited non-zero"; fi; \
	done

# same as test, but with sanitizers on to catch memory errors / UB
memcheck: CXXFLAGS += -fsanitize=address,undefined
memcheck: clean test

clean:
	rm -rf $(BUILD)

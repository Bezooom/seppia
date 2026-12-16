#pragma once

#include "seppia/engine.h"

namespace seppia::cli {

int serve(int argc, char** argv);
int bench(int argc, char** argv);
int ppl(int argc, char** argv);
int validate(int argc, char** argv);
int warmup(int argc, char** argv);
int suffix_build(int argc, char** argv);
int doctor(int argc, char** argv);
int plan(int argc, char** argv);
int run_gpu_plan_dry_run(const Options& options, bool as_json = false);

}

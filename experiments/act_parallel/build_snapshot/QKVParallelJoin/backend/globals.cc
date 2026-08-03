#include "solver.h"
#include "storage.h"

operations_research::Solver solver("sched_alloc");

std::map<std::string, Storage *> g_storage = {
    {"HBM", new Storage("HBM", {HBM_SIZE}, 0)},
	{"D1_0", new Storage("D1_0", {128}, 1)},
	{"D2_0", new Storage("D2_0", {64}, 1)},
	{"D1_1", new Storage("D1_1", {128}, 1)},
	{"D2_1", new Storage("D2_1", {64}, 1)}
};

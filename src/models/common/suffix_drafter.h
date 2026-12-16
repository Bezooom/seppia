#pragma once

#include "seppia/draft.h"

#include <memory>

namespace seppia::draft {

std::unique_ptr<Drafter> make_suffix_drafter(const Settings& settings, int max_ctx_tokens,
                                             Stream stream);

}  // namespace seppia::draft

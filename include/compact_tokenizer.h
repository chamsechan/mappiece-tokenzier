#pragma once
#include "gemma_tokenizer.h"

// Model-neutral API. The gemma namespace remains available for existing callers.
namespace compact { using Tokenizer = gemma::Tokenizer; }

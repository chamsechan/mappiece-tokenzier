#pragma once
// Selection is confined to test drivers; production libraries are independent.
#ifdef GEMMA_USE_REFERENCE
#include "reference_tokenizer.h"
using TestTokenizer = gemma::reference::Tokenizer;
#else
#include "gemma_tokenizer.h"
using TestTokenizer = gemma::Tokenizer;
#endif

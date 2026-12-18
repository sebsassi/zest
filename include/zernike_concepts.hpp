/*
Copyright (c) 2024-2026 Sebastian Sassi

Permission is hereby granted, free of charge, to any person obtaining a copy of 
this software and associated documentation files (the "Software"), to deal in 
the Software without restriction, including without limitation the rights to 
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies 
of the Software, and to permit persons to whom the Software is furnished to do 
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all 
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR 
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, 
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE 
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER 
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, 
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE 
SOFTWARE.
*/
#pragma once

#include <type_traits>

#include "sequence.hpp"
#include "sh_concepts.hpp"
#include "utility_concepts.hpp"
#include "zernike_conventions.hpp"

namespace zest::zt
{

template <typename T, std::size_t inner_rank>
concept has_inner_rank
    = has_inner_tensor_structure<
            T, ((indexing_of<T>() == Indexing::zero_based) ? 4 : 3), inner_rank>
        || has_inner_tensor_structure<T, 1, inner_rank>;

template <typename T, Indexing indexing>
concept anisotropic_zernike_shape
    = st::sh_tagged<T> && zernike_tagged<T> && indexing_tagged<T>
        && st::azimuthal_indexed<
            typename std::remove_cvref_t<T>::template subshape_type<2>, indexing>;

template <typename T>
concept any_anisotropic_zernike_shape = anisotropic_zernike_shape<T, indexing_of<T>()>;

template <typename T>
concept anisotropic_zernike_nonnegative_shape
    = st::sh_tagged<T> && zernike_tagged<T> && indexing_tagged<T>
        && (indexing_of<T>() == Indexing::zero_based)
        && std::same_as<
            remove_tags<typename std::remove_cvref_t<T>::template subshape_type<3>>,
            NullShape>;

template <typename T>
concept isotropic_zernike_shape
    = st::sh_tagged<T> && zernike_tagged<T>
        && (std::same_as<
                remove_tags<typename std::remove_cvref_t<T>::template subshape_type<1>>,
                NullShape>
            || tensor_shaped<typename std::remove_cvref_t<T>::template subshape_type<1>>);

template <typename T>
concept zernike_buffer
    = zernike_tagged<typename std::remove_cvref_t<T>::shape_type>
        && shaped_contiguous_buffer<T>;

template <typename T, Indexing indexing>
concept anisotropic_zernike_expansion
    = shaped_contiguous_buffer<T>
        && anisotropic_zernike_shape<typename std::remove_cvref_t<T>::shape_type, indexing>;

template <typename T>
concept any_anisotropic_zernike_expansion
    = shaped_contiguous_buffer<T>
        && any_anisotropic_zernike_shape<typename std::remove_cvref_t<T>::shape_type>;

template <typename T>
concept isotropic_zernike_expansion
    = shaped_contiguous_buffer<T>
        && isotropic_zernike_shape<typename std::remove_cvref_t<T>::shape_type>;

template <typename T>
concept complex_encoded_real_zernike_expansion
    = shaped_contiguous_buffer<T>
        && complex_float<typename std::remove_cvref_t<T>::value_type>
        && anisotropic_zernike_nonnegative_shape<typename std::remove_cvref_t<T>::shape_type>;

template <typename T, typename S>
concept compatible_with
    = any_anisotropic_zernike_expansion<T> && any_anisotropic_zernike_expansion<S>
        && (std::remove_cvref_t<T>::shape_type::sh_norm == std::remove_cvref_t<S>::shape_type::sh_norm)
        && (std::remove_cvref_t<T>::shape_type::sh_norm == std::remove_cvref_t<S>::shape_type::sh_norm)
        && (std::remove_cvref_t<T>::shape_type::zernike_norm == std::remove_cvref_t<S>::shape_type::zernike_norm)
        && (std::remove_cvref_t<T>::shape_type::indexing == std::remove_cvref_t<S>::shape_type::indexing);

} // namespace zest::zt



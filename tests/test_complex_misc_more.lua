--
-- Complex sort_complex/partition/searchsorted/unique axis/cov/corrcoef.
--

local numlua = require("numlua")
local torch = require("torch")

local function complex_from(real, imag, dtype)
  dtype = dtype or "float64"
  return torch.complex(torch.tensor(real, { dtype = dtype }),
    torch.tensor(imag, { dtype = dtype }))
end

test("sort_complex returns lexicographically sorted complex arrays", function()
  local values = complex_from({ 3, 1, 3, 2 }, { -2, 2, 5, -1 })
  local sorted = numlua.sort_complex(values)
  assert_true(sorted:is_complex())
  assert_eq(sorted:dtype(), "complex128")
  assert_near(sorted:real():totable(), { 1, 2, 3, 3 }, 1e-9)
  assert_near(sorted:imag():totable(), { 2, -1, -2, 5 }, 1e-9)
  local real = numlua.array({ 5, 2, 3 }, { dtype = "int64" })
  local converted = numlua.sort_complex(real)
  assert_true(converted:is_complex())
  assert_eq(converted:dtype(), "complex128")
  assert_near(converted:real():totable(), { 2, 3, 5 }, 0)
  assert_near(converted:imag():totable(), { 0, 0, 0 }, 0)
  local small = numlua.array({ 2, 1 }, { dtype = "int8" })
  assert_eq(numlua.sort_complex(small):dtype(), "complex64")
end)

test("partition/argpartition support complex inputs", function()
  local values = complex_from({ 4, 1, 3, 2 }, { 0, 4, 2, 3 })
  local partitioned = numlua.partition(values, { 2 })
  assert_true(partitioned:is_complex())
  assert_near(partitioned:real():totable(), { 1, 2, 3, 4 }, 1e-9)
  assert_near(partitioned:imag():totable(), { 4, 3, 2, 0 }, 1e-9)
  local indices = numlua.argpartition(values, { 2 })
  assert_eq(indices:dtype(), "int64")
  assert_tensor(indices, { 2, 4, 3, 1 })
  local matrix = complex_from({ { 3, 1 }, { 4, 2 } },
    { { 0, 1 }, { 2, 3 } })
  local by_row = numlua.partition(matrix, { 1 }, 2)
  assert_true(by_row:is_complex())
  assert_near(by_row:real():totable(), { { 1, 3 }, { 2, 4 } }, 1e-9)
  assert_error(function() numlua.partition(values, { 5 }) end,
    "kth")
end)

test("searchsorted/digitize order complex values", function()
  local sorted = complex_from({ 1, 2, 2, 3 }, { 2, -1, 1, 0 })
  local query = complex_from({ 2, 2, 2 }, { -1, 0, 1 })
  local positions = numlua.searchsorted(sorted, query)
  assert_eq(positions:dtype(), "int64")
  assert_tensor(positions, { 2, 3, 3 })
  local right = numlua.searchsorted(sorted, query, "right")
  assert_tensor(right, { 3, 3, 4 })
  assert_eq(numlua.searchsorted(sorted, 3), 4)
  assert_eq(numlua.searchsorted(sorted, 4), 5)
  local bins = numlua.digitize(query, sorted)
  assert_eq(bins:dtype(), "int64")
  assert_tensor(bins, { 2, 3, 3 })
  local matrix_query = numlua.searchsorted(sorted, query)
  assert_shape(matrix_query, { 3 })
  local unsorted_sorted = numlua.sort(sorted, nil, true)
  assert_eq(numlua.searchsorted(unsorted_sorted, 1,
    "left", { 4, 3, 2, 1 }), 1)
end)

test("unique axis supports complex slices", function()
  local matrix = complex_from({ { 1, 2, 1 }, { 0, 1, 0 } },
    { { 0, 1, 0 }, { 1, 2, 1 } })
  local values = numlua.unique(matrix, { axis = 2 })
  assert_true(values:is_complex())
  assert_shape(values, { 2, 2 })
  assert_near(values:real():totable(), { { 1, 2 }, { 0, 1 } }, 0)
  assert_near(values:imag():totable(), { { 0, 1 }, { 1, 2 } }, 0)
  local unique_values, index, inverse, counts = numlua.unique(matrix, {
    axis = 2, return_index = true, return_inverse = true,
    return_counts = true,
  })
  assert_shape(unique_values, { 2, 2 })
  assert_tensor(index, { 1, 2 })
  assert_tensor(inverse, { 1, 2, 1 })
  assert_tensor(counts, { 2, 1 })
  local unsorted = numlua.unique(matrix, { axis = 2, sorted = false })
  assert_shape(unsorted, { 2, 2 })
  assert_error(function()
    numlua.unique(matrix, { axis = 3 })
  end, "out of range")
end)

test("cov/corrcoef use Hermitian products for complex inputs", function()
  local data = complex_from({ 1, 2, 3 }, { 0, 1, 1 })
  local variance = numlua.cov(data)
  assert_true(variance:is_complex())
  local expected = ((1 - 2) ^ 2 + (2 - 2) ^ 2 + (3 - 2) ^ 2 +
    (0 - 2 / 3) ^ 2 + (1 - 2 / 3) ^ 2 + (1 - 2 / 3) ^ 2) / 2
  assert_near(variance:real():item(), expected, 1e-9)
  assert_near(variance:imag():item(), 0, 1e-9)
  local matrix = complex_from({ { 1, 2, 3 }, { 3, 2, 1 } },
    { { 0, 1, 1 }, { 1, 1, 0 } })
  local covariance = numlua.cov(matrix)
  assert_true(covariance:is_complex())
  assert_shape(covariance, { 2, 2 })
  assert_near(covariance:real():totable(),
    { { covariance:real():get(1, 1), covariance:real():get(1, 2) },
      { covariance:real():get(1, 2), covariance:real():get(2, 2) } },
    1e-9)
  assert_near(covariance:imag():get(1, 1), 0, 1e-9)
  assert_near(covariance:imag():get(2, 2), 0, 1e-9)
  assert_near(covariance:imag():get(2, 1), -covariance:imag():get(1, 2),
    1e-9)
  local weighted = numlua.cov(matrix, nil, true, 1, { 1, 2, 1 })
  assert_true(weighted:is_complex())
  assert_shape(weighted, { 2, 2 })
  local correlation = numlua.corrcoef(matrix)
  assert_true(correlation:is_complex())
  assert_near(correlation:real():get(1, 1), 1, 1e-9)
  assert_near(correlation:real():get(2, 2), 1, 1e-9)
  assert_near(correlation:imag():get(1, 1), 0, 1e-9)
  assert_true(math.abs(correlation:real():get(1, 2)) <= 1 + 1e-9)
end)

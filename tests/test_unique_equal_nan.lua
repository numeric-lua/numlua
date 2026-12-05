--
-- unique equal_nan handling.
--

local numlua = require("numlua")

local function nan()
  return 0 / 0
end

test("unique equal_nan collapses NaN values", function()
  local values = numlua.array({ nan(), 1, nan(), 2 }, { dtype = "float64" })
  local unique, counts = numlua.unique(values, {
    equal_nan = true, return_counts = true,
  })
  assert_eq(unique:numel(), 3)
  assert_near(counts:sum():item(), 4, 0)
  assert_eq(counts:get(3), 2)
end)

test("unique axis equal_nan controls NaN rows", function()
  local values = numlua.array({
    { nan(), 1 }, { nan(), 1 }, { 2, 3 },
  }, { dtype = "float64" })
  local distinct = numlua.unique(values, { axis = 1 })
  local collapsed = numlua.unique(values, { axis = 1, equal_nan = true })
  assert_eq(distinct:size(1), 3)
  assert_eq(collapsed:size(1), 2)
end)

test("unique_values accepts equal_nan", function()
  local values = numlua.array({ nan(), nan() }, { dtype = "float64" })
  assert_eq(numlua.unique_values(values, nil, true):numel(), 1)
end)

test("unique_counts accepts equal_nan", function()
  local values = numlua.array({ nan(), nan(), 1 }, { dtype = "float64" })
  local unique, counts = numlua.unique_counts(values, nil, true)
  assert_eq(unique:numel(), 2)
  assert_near(counts:sum():item(), 3, 0)
end)

test("unique_all accepts equal_nan", function()
  local values = numlua.array({ nan(), nan(), 1 }, { dtype = "float64" })
  local unique, index, inverse, counts = numlua.unique_all(values, nil, true)
  assert_eq(unique:numel(), 2)
  assert_eq(index:numel(), 2)
  assert_eq(inverse:numel(), 3)
  assert_near(counts:sum():item(), 3, 0)
end)

test("unique_inverse and index collapse NaN positions", function()
  local values = numlua.array({ nan(), 1, nan(), 2 }, { dtype = "float64" })
  local unique, index, inverse, counts = numlua.unique(values, {
    equal_nan = true,
    return_index = true,
    return_inverse = true,
    return_counts = true,
  })
  assert_eq(unique:numel(), 3)
  assert_eq(index:get(3), 1)
  assert_eq(inverse:get(1), 3)
  assert_eq(inverse:get(3), 3)
  assert_eq(counts:get(3), 2)

  local wrapper_values, wrapper_inverse = numlua.unique_inverse(values, nil,
    true)
  assert_eq(wrapper_values:numel(), 3)
  assert_eq(wrapper_inverse:get(1), 3)
  assert_eq(wrapper_inverse:get(3), 3)
end)

--
-- asarray_chkfinite/require and linalg aliases.
--

local numlua = require("numlua")

test("asarray_chkfinite accepts tables and rejects NaN", function()
  assert_tensor(numlua.asarray_chkfinite({ 1, 2 }), { 1, 2 })
  assert_error(function() numlua.asarray_chkfinite({ 1, 0 / 0 }) end,
    "infs or NaNs")
end)

test("require converts dtype and C order", function()
  local result = numlua.require({ 1, 2 }, "float64", { "C" })
  assert_dtype(result, "float64")
  assert_true(result:is_contiguous())
  assert_error(function() numlua.require({ 1 }, nil, { "F" }) end,
    "not supported")
end)

test("linalg.cross accepts tables", function()
  assert_tensor(numlua.linalg.cross({ 1, 0, 0 }, { 0, 1, 0 }),
    { 0, 0, 1 })
end)

test("linalg.matmul accepts tables", function()
  assert_tensor(numlua.linalg.matmul({ { 1, 2 } }, { { 3 }, { 4 } }),
    { { 11 } })
end)

test("linalg.outer accepts tables", function()
  assert_tensor(numlua.linalg.outer({ 1, 2 }, { 3, 4 }),
    { { 3, 4 }, { 6, 8 } })
end)

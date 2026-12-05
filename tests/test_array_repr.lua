--
-- array_repr formatting.
--

local numlua = require("numlua")

test("array_repr wraps array2string", function()
  assert_eq(numlua.array_repr(numlua.array({ 1, 2 },
    { dtype = "int64" })), "array([1 2])")
  assert_eq(numlua.array_repr(numlua.array({ 1.234 },
    { dtype = "float64" }), { precision = 2 }), "array([1.2])")
  assert_error(function() numlua.array_repr({ 1 }) end, "expects a tensor")
end)

test("array_repr can include the dtype", function()
  assert_eq(numlua.array_repr(numlua.array({ 1, 2 },
    { dtype = "int64" }), { dtype = true }), "array([1 2], dtype=int64)")
  assert_eq(numlua.array_repr(numlua.array({ 1.5 },
    { dtype = "float32" }), { dtype = true }), "array([1.5], dtype=float32)")
end)

test("array_repr dtype=auto skips float32", function()
  assert_eq(numlua.array_repr(numlua.array({ 1.5 },
    { dtype = "float32" }), { dtype = "auto" }), "array([1.5])")
  assert_eq(numlua.array_repr(numlua.array({ 1.5 },
    { dtype = "float64" }), { dtype = "auto" }), "array([1.5], dtype=float64)")
end)

test("array_repr dtype=false suppresses the suffix", function()
  assert_eq(numlua.array_repr(numlua.array({ 1 },
    { dtype = "int64" }), { dtype = false }), "array([1])")
end)

test("array_repr combines dtype with print options", function()
  assert_eq(numlua.array_repr(numlua.array({ 1.234 },
    { dtype = "float64" }), { dtype = true, precision = 2 }),
    "array([1.2], dtype=float64)")
end)

test("array_repr validates dtype", function()
  assert_error(function()
    numlua.array_repr(numlua.zeros(1), { dtype = "yes" })
  end, "dtype")
  assert_error(function()
    numlua.array_repr(numlua.zeros(1), { dtype = 1 })
  end, "dtype")
end)

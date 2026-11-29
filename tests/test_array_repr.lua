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

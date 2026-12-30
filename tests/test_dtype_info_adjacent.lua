--
-- iinfo/finfo, casting modes, and vectorized adjacent-double helpers.
--

local numlua = require("numlua")

test("iinfo reports integer limits", function()
  local int8 = numlua.iinfo("int8")
  assert_eq(int8.bits, 8)
  assert_eq(int8.min, -128)
  assert_eq(int8.max, 127)
  assert_eq(numlua.iinfo("uint8").max, 255)
  assert_eq(numlua.iinfo("bool").max, 1)
  assert_error(function() numlua.iinfo("float32") end, "integer")
end)

test("finfo reports floating-point limits", function()
  local single = numlua.finfo("float32")
  assert_eq(single.bits, 32)
  assert_eq(single.eps, 2 ^ -23)
  assert_eq(single.tiny, 2 ^ -126)
  assert_near(single.max, 3.4028234663852886e38, 1e30)
  assert_eq(numlua.finfo("float64").eps, 2 ^ -52)
  assert_error(function() numlua.finfo("int32") end, "floating")
end)

test("can_cast supports casting modes", function()
  assert_eq(numlua.can_cast("int8", "int64"), true)
  assert_eq(numlua.can_cast("int64", "int8"), false)
  assert_eq(numlua.can_cast("int64", "int8", "same_kind"), true)
  assert_eq(numlua.can_cast("float64", "float32", "same_kind"), true)
  assert_eq(numlua.can_cast("float32", "int32", "unsafe"), true)
  assert_eq(numlua.can_cast("int8", "int64", "no"), false)
  assert_error(function() numlua.can_cast("int8", "int64", "bad") end,
    "casting")
end)

test("nextafter vectorizes over float64 tensors", function()
  local values = numlua.nextafter(numlua.array({ 1, 1, 0 },
    { dtype = "float64" }), numlua.array({ 2, 0, 1 },
    { dtype = "float64" }))
  assert_eq(values:get(1), 1 + 2 ^ -52)
  assert_eq(values:get(2), 1 - 2 ^ -53)
  assert_eq(values:get(3), 2 ^ -1074)
  assert_shape(values, { 3 })
end)

test("spacing vectorizes and validates dtypes", function()
  local values = numlua.spacing(numlua.array({ 1, -1, 0 },
    { dtype = "float64" }))
  assert_eq(values:get(1), 2 ^ -52)
  assert_eq(values:get(2), -(2 ^ -52))
  assert_eq(values:get(3), 2 ^ -1074)
  local small = numlua.spacing(numlua.array({ 1, 0 }, { dtype = "float32" }))
  assert_eq(small:dtype(), "float32")
  assert_near(small:get(1), 2 ^ -23, 1e-15)
  assert_near(small:get(2), 2 ^ -149, 1e-50)
  assert_error(function() numlua.spacing(numlua.array({ 1 },
    { dtype = "int64" })) end, "float")
end)

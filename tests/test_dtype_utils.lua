--
-- dtype character utilities.
--

local numlua = require("numlua")

test("typename/obj2sctype/sctype2char map dtype names", function()
  assert_eq(numlua.typename("i"), "int32")
  assert_eq(numlua.typename("float64"), "float64")
  assert_eq(numlua.obj2sctype("int16"), "int16")
  assert_eq(numlua.obj2sctype(numlua.zeros(1)), "float32")
  assert_eq(numlua.obj2sctype("nope"), nil)
  assert_eq(numlua.obj2sctype("nope", "float64"), "float64")
  assert_eq(numlua.sctype2char("int64"), "l")
  assert_eq(numlua.sctype2char("bool"), "?")
  assert_error(function() numlua.typename("nope") end, "dtype")
  assert_error(function() numlua.obj2sctype("nope", 1) end, "default")
end)

test("common_type promotes dtype inputs", function()
  assert_eq(numlua.common_type("int32", "float32"), "float64")
  assert_eq(numlua.common_type(numlua.zeros(1), "int16"), "float32")
  assert_error(function() numlua.common_type() end, "at least one")
end)

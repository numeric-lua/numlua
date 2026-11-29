--
-- dtype group predicates.
--

local numlua = require("numlua")

test("issubdtype recognizes concrete dtypes and groups", function()
  assert_eq(numlua.issubdtype("int64", "int64"), true)
  assert_eq(numlua.issubdtype("int8", "integer"), true)
  assert_eq(numlua.issubdtype("uint8", "signedinteger"), false)
  assert_eq(numlua.issubdtype("uint8", "unsignedinteger"), true)
  assert_eq(numlua.issubdtype("float32", "floating"), true)
  assert_eq(numlua.issubdtype("bool", "number"), false)
  assert_eq(numlua.issubdtype("bool", "generic"), true)
  assert_eq(numlua.issubclass_("float64", "inexact"), true)
  assert_eq(numlua.issubdtype(numlua.zeros(1), "number"), true)
end)

test("issubdtype validates dtype names", function()
  assert_error(function() numlua.issubdtype("nope", "number") end, "dtype")
  assert_error(function() numlua.issubdtype("int64", "nope") end, "dtype")
end)

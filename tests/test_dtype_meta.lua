--
-- Additional dtype introspection helpers.
--

local numlua = require("numlua")

test("issctype/issubsctype validate dtype representations", function()
  assert_eq(numlua.issctype("int32"), true)
  assert_eq(numlua.issctype("nope"), false)
  assert_eq(numlua.issctype(numlua.zeros(1)), false)
  assert_eq(numlua.issubsctype("int32", "integer"), true)
end)

test("maximum_sctype promotes within a kind", function()
  assert_eq(numlua.maximum_sctype("int8"), "int64")
  assert_eq(numlua.maximum_sctype("uint8"), "uint8")
  assert_eq(numlua.maximum_sctype("float32"), "float64")
  assert_eq(numlua.maximum_sctype("bool"), "bool")
  assert_eq(numlua.maximum_sctype(numlua.zeros(1)), "float64")
  assert_error(function() numlua.maximum_sctype("nope") end, "dtype")
end)

test("mintypecode promotes character lists", function()
  assert_eq(numlua.mintypecode({ "b", "h" }), "h")
  assert_eq(numlua.mintypecode({ "f", "d" }), "d")
  assert_eq(numlua.mintypecode({}, nil, "f"), "f")
  assert_eq(numlua.mintypecode({ "h" }, "bh"), "h")
  assert_eq(numlua.mintypecode({ "d" }, "bh"), "d")
  assert_error(function() numlua.mintypecode({ "z" }) end, "dtype")
end)

test("find_common_type promotes both type lists", function()
  assert_eq(numlua.find_common_type({ "int32" }, { "float32" }), "float64")
  assert_eq(numlua.find_common_type({}, {}), "float64")
  assert_eq(numlua.find_common_type({ numlua.zeros(1) }, { "int16" }),
    "float32")
  assert_error(function() numlua.find_common_type("int32", {}) end, "table")
end)

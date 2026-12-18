--
-- Table dtype inference in dtype helpers and round decimals.
--

local numlua = require("numlua")

test("result_type infers table dtypes", function()
  assert_eq(numlua.result_type({ 1, 2 }), numlua.dtype({ 1, 2 }))
  assert_eq(numlua.result_type({ { 1, 2 } }, "float64"), "float64")
end)

test("common_type accepts tables", function()
  assert_eq(numlua.common_type({ 1, 2 }, "float32"),
    numlua.result_type(numlua.dtype({ 1, 2 }), "float32"))
end)

test("find_common_type accepts table entries", function()
  assert_eq(numlua.find_common_type({ { 1, 2 } }, { "float32" }),
    numlua.result_type(numlua.dtype({ 1, 2 }), "float32"))
end)

test("can_cast accepts tables as source dtype", function()
  assert_eq(numlua.can_cast({ 1, 2 }, "float64", "unsafe"), true)
  assert_eq(numlua.issctype({ 1, 2 }), false)
end)

test("round and round_ accept decimals", function()
  assert_tensor(numlua.round({ 1.234, 5.678 }, 2), { 1.23, 5.68 })
  assert_tensor(numlua.round_({ 1.6, -1.6 }), { 2, -2 })
end)

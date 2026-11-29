--
-- packbits/unpackbits along an axis.
--

local numlua = require("numlua")

test("packbits and unpackbits support an axis", function()
  local bits = numlua.array({
    { 1, 0, 1, 0, 0, 0, 0, 1 },
    { 0, 0, 0, 0, 1, 1, 0, 0 },
  }, { dtype = "uint8" })
  local packed = numlua.packbits(bits, "big", 2)
  assert_shape(packed, { 2, 1 })
  assert_tensor(packed, { { 161 }, { 12 } })
  assert_tensor(numlua.unpackbits(packed, nil, "big", 2), bits:totable())

  local columns = bits:t()
  local packed_axis1 = numlua.packbits(columns, "big", 1)
  assert_shape(packed_axis1, { 1, 2 })
  assert_tensor(packed_axis1, { { 161, 12 } })
  assert_tensor(numlua.unpackbits(packed_axis1, nil, "big", 1),
    columns:totable())
end)

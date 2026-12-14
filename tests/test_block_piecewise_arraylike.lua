--
-- Array-like inputs for block/piecewise helpers.
--

local numlua = require("numlua")

test("block accepts flat table blocks", function()
  local result = numlua.block({
    { { 1, 2 }, { 3, 4 } },
    { { 5, 6 }, { 7, 8 } },
  })
  assert_tensor(result, { { 1, 2, 5, 6 }, { 3, 4, 7, 8 } })
end)

test("block accepts nested table blocks", function()
  local result = numlua.block({
    { { { 1, 2 } }, { { 3, 4 } } },
  })
  assert_shape(result, { 1, 4 })
end)

test("piecewise accepts a table input", function()
  assert_tensor(numlua.piecewise({ -1, 1 },
    { { true, false } }, { 0, 1 }), { 0, 1 })
end)

test("piecewise accepts table conditions", function()
  assert_tensor(numlua.piecewise({ -1, 1 },
    { { true, false } }, { 5 }), { 5, 0 })
end)

test("piecewise accepts table choices", function()
  assert_tensor(numlua.piecewise({ -1, 1 },
    { { true, false } }, { { 7, 8 } }), { 7, 0 })
end)

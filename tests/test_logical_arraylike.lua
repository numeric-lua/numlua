--
-- Array-like inputs for logical ufuncs and where.
--

local numlua = require("numlua")

test("logical_and accepts tables", function()
  assert_tensor(numlua.logical_and({ 1, 0 }, { 1, 1 }), { true, false })
end)

test("logical_or accepts tables", function()
  assert_tensor(numlua.logical_or({ 0, 0 }, { 0, 2 }), { false, true })
end)

test("logical_xor accepts tables", function()
  assert_tensor(numlua.logical_xor({ 1, 1 }, { 1, 0 }), { false, true })
end)

test("logical_not accepts a table", function()
  assert_tensor(numlua.logical_not({ 0, 3 }), { true, false })
end)

test("where accepts tables", function()
  assert_tensor(numlua.where({ 1, 0 }, { 10, 20 }, { 30, 40 }),
    { 10, 40 })
end)

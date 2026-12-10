--
-- Array-like inputs for shape helpers.
--

local numlua = require("numlua")

test("reshape accepts a table", function()
  assert_shape(numlua.reshape({ 1, 2, 3, 4 }, { 2, 2 }), { 2, 2 })
end)

test("ravel accepts a table", function()
  assert_tensor(numlua.ravel({ { 1, 2 }, { 3, 4 } }),
    { 1, 2, 3, 4 })
end)

test("squeeze accepts a table", function()
  assert_shape(numlua.squeeze({ { 1 }, { 2 } }), { 2 })
end)

test("transpose accepts a table", function()
  assert_tensor(numlua.transpose({ { 1, 2, 3 }, { 4, 5, 6 } }),
    { { 1, 4 }, { 2, 5 }, { 3, 6 } })
end)

test("swapaxes accepts a table", function()
  assert_shape(numlua.swapaxes({ { 1, 2, 3 }, { 4, 5, 6 } }, 1, 2),
    { 3, 2 })
end)

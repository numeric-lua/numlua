--
-- Array-like inputs for flip/roll/rot90/rollaxis.
--

local numlua = require("numlua")

test("flip accepts a table", function()
  assert_tensor(numlua.flip({ { 1, 2 }, { 3, 4 } }),
    { { 4, 3 }, { 2, 1 } })
end)

test("roll accepts a table", function()
  assert_tensor(numlua.roll({ 1, 2, 3 }, 1), { 3, 1, 2 })
end)

test("rot90 accepts a table", function()
  assert_tensor(numlua.rot90({ { 1, 2 }, { 3, 4 } }, 1),
    { { 2, 4 }, { 1, 3 } })
end)

test("rollaxis accepts a table", function()
  local values = { { { 1, 2 }, { 3, 4 } }, { { 5, 6 }, { 7, 8 } } }
  assert_shape(numlua.rollaxis(values, 3, 1), { 2, 2, 2 })
end)

test("fliplr/flipud accept tables", function()
  assert_tensor(numlua.fliplr({ { 1, 2 }, { 3, 4 } }),
    { { 2, 1 }, { 4, 3 } })
  assert_tensor(numlua.flipud({ { 1, 2 }, { 3, 4 } }),
    { { 3, 4 }, { 1, 2 } })
end)

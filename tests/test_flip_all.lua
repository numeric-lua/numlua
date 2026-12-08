--
-- flip without an axis.
--

local numlua = require("numlua")

test("flip with no axis reverses every axis", function()
  local values = numlua.array({ { 1, 2 }, { 3, 4 } },
    { dtype = "int64" })
  assert_tensor(numlua.flip(values), { { 4, 3 }, { 2, 1 } })
end)

test("flip with no axis handles 3-D tensors", function()
  local values = numlua.arange(1, 9):reshape(2, 2, 2)
  local flipped = numlua.flip(values)
  assert_eq(flipped:get(1, 1, 1), 8)
  assert_eq(flipped:get(2, 2, 2), 1)
end)

test("flip with an axis table still works", function()
  local values = numlua.array({ { 1, 2 }, { 3, 4 } },
    { dtype = "int64" })
  assert_tensor(numlua.flip(values, { 2 }), { { 2, 1 }, { 4, 3 } })
end)

test("flip with no axis accepts negative axes explicitly", function()
  local values = numlua.array({ { 1, 2 }, { 3, 4 } },
    { dtype = "int64" })
  assert_tensor(numlua.flip(values, -1), { { 2, 1 }, { 4, 3 } })
end)

test("flip of a 0-D tensor is unchanged", function()
  local value = numlua.array(5, { dtype = "int64" })
  assert_eq(numlua.flip(value):item(), 5)
end)

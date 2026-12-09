--
-- slice positions for insert.
--

local numlua = require("numlua")

test("insert accepts a flat slice", function()
  local values = numlua.array({ 1, 2, 3 }, { dtype = "int64" })
  assert_tensor(numlua.insert(values, numlua.slice(1, 3), { 9, 8, 7 }),
    { 9, 1, 8, 2, 7, 3 })
end)

test("insert accepts an axis slice", function()
  local values = numlua.array({ { 1, 2 }, { 3, 4 } },
    { dtype = "int64" })
  local inserted = numlua.insert(values, numlua.slice(1, 2),
    { { 7, 6 }, { 5, 4 } }, 2)
  assert_tensor(inserted, { { 7, 1, 6, 2 }, { 5, 3, 4, 4 } })
end)

test("insert normalizes negative slice bounds", function()
  local values = numlua.array({ 1, 2, 3 }, { dtype = "int64" })
  assert_tensor(numlua.insert(values, numlua.slice(-2, -1), { 8, 9 }),
    { 1, 8, 2, 9, 3 })
end)

test("insert honors a slice step", function()
  local values = numlua.array({ 1, 2, 3, 4 }, { dtype = "int64" })
  assert_tensor(numlua.insert(values, numlua.slice(1, 3, 2), { 7, 8 }),
    { 7, 1, 2, 8, 3, 4 })
end)

test("insert validates slice bounds", function()
  local values = numlua.array({ 1, 2 }, { dtype = "int64" })
  assert_error(function()
    numlua.insert(values, numlua.slice(1, 4), { 7, 8, 9, 6 })
  end, "out of range")
end)

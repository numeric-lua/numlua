--
-- Multiple insertion positions.
--

local numlua = require("numlua")

test("insert supports multiple flat positions", function()
  local values = numlua.array({ 1, 2, 3 }, { dtype = "int64" })
  assert_tensor(numlua.insert(values, { 1, 3 }, { 9, 8 }),
    { 9, 1, 2, 8, 3 })
end)

test("insert broadcasts a scalar over positions", function()
  local values = numlua.array({ 1, 2 }, { dtype = "int64" })
  assert_tensor(numlua.insert(values, { 1, 2 }, 9), { 9, 1, 9, 2 })
end)

test("insert supports multiple axis positions", function()
  local values = numlua.array({ { 1, 2, 3 }, { 4, 5, 6 } },
    { dtype = "int64" })
  local inserted = numlua.insert(values, { 1, 3 },
    { { 9, 8 }, { 7, 6 } }, 2)
  assert_tensor(inserted, {
    { 9, 1, 2, 8, 3 }, { 7, 4, 5, 6, 6 },
  })
end)

test("insert normalizes negative positions", function()
  local values = numlua.array({ 1, 2, 3 }, { dtype = "int64" })
  assert_tensor(numlua.insert(values, { -1, 2 }, { 8, 9 }),
    { 1, 9, 2, 8, 3 })
end)

test("insert validates multiple payload lengths", function()
  local values = numlua.array({ 1, 2 }, { dtype = "int64" })
  assert_error(function()
    numlua.insert(values, { 1, 2 }, { 9 })
  end, "length")
  assert_error(function()
    numlua.insert(values, { 1, 2 }, { 9, 8, 7 })
  end, "length")
end)

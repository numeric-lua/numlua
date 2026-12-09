--
-- Insert slice bounds include the append position.
--

local numlua = require("numlua")

test("insert slice can append at size+1", function()
  local values = numlua.array({ 1, 2, 3 }, { dtype = "int64" })
  assert_tensor(numlua.insert(values, numlua.slice(4, 4), { 9 }),
    { 1, 2, 3, 9 })
end)

test("insert slice defaults include the append position", function()
  local values = numlua.array({ 1, 2 }, { dtype = "int64" })
  assert_tensor(numlua.insert(values, numlua.slice(3), { 8 }),
    { 1, 2, 8 })
end)

test("insert slice handles negative stop", function()
  local values = numlua.array({ 1, 2, 3 }, { dtype = "int64" })
  assert_tensor(numlua.insert(values, numlua.slice(1, -1), { 8, 9, 7 }),
    { 8, 1, 9, 2, 7, 3 })
end)

test("insert slice can step through append positions", function()
  local values = numlua.array({ 1, 2 }, { dtype = "int64" })
  assert_tensor(numlua.insert(values, numlua.slice(1, 3, 2), { 7, 8 }),
    { 7, 1, 2, 8 })
end)

test("insert slice rejects bounds beyond size+1", function()
  local values = numlua.array({ 1, 2 }, { dtype = "int64" })
  assert_error(function()
    numlua.insert(values, numlua.slice(1, 4), { 7, 8, 9, 6 })
  end, "out of range")
end)

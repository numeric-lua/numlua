--
-- Array-like inputs for in-place/along-axis helpers.
--

local numlua = require("numlua")

test("putmask accepts a table input", function()
  local result = numlua.putmask({ 1, 2, 3 }, { true, false, true }, 9)
  assert_tensor(result, { 9, 2, 9 })
end)

test("place accepts a table input", function()
  local result = numlua.place({ 1, 2, 3 }, { false, true, true }, 8)
  assert_tensor(result, { 1, 8, 8 })
end)

test("fill_diagonal accepts a table", function()
  local result = numlua.fill_diagonal({ { 1, 2 }, { 3, 4 } }, 0)
  assert_tensor(result, { { 0, 2 }, { 3, 0 } })
end)

test("take_along_axis accepts a table input", function()
  assert_tensor(numlua.take_along_axis({ 10, 20, 30 }, { 3, 1 }, 1),
    { 30, 10 })
end)

test("put_along_axis accepts a table input", function()
  local result = numlua.put_along_axis({ 10, 20, 30 }, { 1, 3 }, { 1, 3 }, 1)
  assert_tensor(result, { 1, 20, 3 })
end)

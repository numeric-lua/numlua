--
-- Array-like inputs for enumerate/bits/extract helpers.
--

local numlua = require("numlua")

test("ndenumerate accepts a table", function()
  local seen = {}
  for index, value in numlua.ndenumerate({ { 1, 2 } }) do
    seen[#seen + 1] = { table.concat(index, ","), value }
  end
  assert_eq(seen[1][1], "1,1")
  assert_eq(seen[1][2], 1)
  assert_eq(seen[2][1], "1,2")
  assert_eq(seen[2][2], 2)
end)

test("isfortran accepts a table", function()
  assert_eq(numlua.isfortran({ { 1, 2 } }), false)
end)

test("packbits accepts a table", function()
  assert_tensor(numlua.packbits({ 1, 0, 1, 0, 0, 0, 0, 0 }), { 160 })
end)

test("unpackbits accepts a table", function()
  assert_tensor(numlua.unpackbits({ 160 }),
    { 1, 0, 1, 0, 0, 0, 0, 0 })
end)

test("extract accepts a table input", function()
  assert_tensor(numlua.extract({ true, false, true }, { 1, 2, 3 }),
    { 1, 3 })
end)

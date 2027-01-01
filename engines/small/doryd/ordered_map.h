// A small string-keyed map that keeps the order in which keys were added, as
// Python and Java maps on the other side of the door do. Tool definitions are
// written into the prompt in that order, so sorting them would change the prompt.
#pragma once
#include <string>
#include <utility>
#include <vector>

namespace doryd {

template <typename V> class OrderedMap {
public:
    using Item = std::pair<std::string, V>;
    OrderedMap() = default;
    OrderedMap(std::initializer_list<Item> items) { for (const auto & it : items) (*this)[it.first] = it.second; }

    V & operator[](const std::string & key) {
        for (auto & it : items_) if (it.first == key) return it.second;
        items_.emplace_back(key, V());
        return items_.back().second;
    }
    auto find(const std::string & key) const {
        auto it = items_.begin();
        while (it != items_.end() && it->first != key) ++it;
        return it;
    }
    size_t count(const std::string & key) const { return find(key) != items_.end(); }
    auto begin() const { return items_.begin(); }
    auto end() const { return items_.end(); }
    size_t size() const { return items_.size(); }
    bool empty() const { return items_.empty(); }

private:
    std::vector<Item> items_;
};

} // namespace doryd

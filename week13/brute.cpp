// Independent, unpruned enumeration with Sr fixed by translation.
// Stream format (from brute.py): g, weighted self term, then four pair tables.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <sys/resource.h>
#include <vector>

using Energy = std::int64_t;
int main() {
    const auto start = std::chrono::steady_clock::now();
    int g;
    Energy self;
    if (!(std::cin >> g >> self) || g < 2 || g > 8) return 2;
    const int n = g*g*g;
    std::array<std::vector<Energy>, 4> energy;
    for (auto& table : energy) {
        table.resize(n);
        for (auto& value : table) if (!(std::cin >> value)) return 2;
    }
    const auto& [sr_ti, sr_o, ti_o, o_o] = energy;
    std::vector<int> shift(n*n);
    std::vector<Energy> oxygen(n*n);
    for (int i=0; i<n; ++i) for (int j=0; j<n; ++j) {
        int dx=(j/(g*g)-i/(g*g)+g)%g;
        int dy=(j/g%g-i/g%g+g)%g;
        int dz=(j%g-i%g+g)%g;
        int d=(dx*g+dy)*g+dz;
        shift[i*n+j]=d;
        oxygen[i*n+j]=o_o[d];
    }
    Energy best=std::numeric_limits<Energy>::max();
    std::uint64_t count=0;
    std::array<int,4> witness{};
    for (int t=1; t<n; ++t) {
        std::vector<int> site;
        std::vector<Energy> one;
        for (int s=1; s<n; ++s) if (s!=t) {
            site.push_back(s);
            one.push_back(sr_o[s]+ti_o[shift[t*n+s]]);
        }
        const int k=static_cast<int>(site.size());
        // Contiguous rows allow vectorization; all distinct triples are still visited.
        std::vector<Energy> row(k*k), partial(k);
        for (int a=0; a<k; ++a) for (int b=0; b<k; ++b)
            row[a*k+b]=oxygen[site[a]*n+site[b]];
        for (int a=0; a<k-2; ++a) {
            for (int c=a+2; c<k; ++c) partial[c]=one[c]+row[a*k+c];
            for (int b=a+1; b<k-1; ++b) {
                const Energy fixed=self+sr_ti[t]+one[a]+one[b]+row[a*k+b];
                Energy suffix_min=std::numeric_limits<Energy>::max();
                for (int c=b+1; c<k; ++c)
                    suffix_min=std::min(suffix_min,partial[c]+row[b*k+c]);
                count+=k-b-1;
                if (fixed+suffix_min < best) {
                    int c=b+1;
                    while (partial[c]+row[b*k+c]!=suffix_min) ++c;
                    best=fixed+suffix_min;
                    witness={t,site[a],site[b],site[c]};
                }
            }
        }
    }
    struct rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    auto seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    auto [t,a,b,c]=witness;
    std::cout<<"{\"grid\":"<<g<<",\"energy_units\":"<<best<<",\"sites\":{\"Sr\":[0],\"Ti\":["<<t
             <<"],\"O\":["<<a<<","<<b<<","<<c<<"]},\"enumerated\":"<<count
             <<",\"elapsed_seconds\":"<<seconds<<",\"peak_rss_kib\":"<<usage.ru_maxrss<<"}\n";
}
